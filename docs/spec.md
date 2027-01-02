# ptmweight — design (binding)

Status: v1, 2026-12-28. Owner: Abhinav Mishra. Changes only with the owner's agreement, recorded in `PROGRESS.md`.

## 0. Scope

ptmweight is one Rust library with two **presets** for the same model:

- `kinopt`: kinase → phosphosite, with the behaviour of **KinOpt 0.14.0**;
- `tfopt`: TF → mRNA, with the behaviour of **TFOpt 0.4.0**.

Each preset has two **modes**:

- `static`: one α, β (and optional b) per edge or component. Same settings, defaults, objective, constraints and
  outputs as the Python tool. "Same behaviour" means the same optimum (§10, ACCEPTANCE A3), not the same bits;
- `smooth`: time-resolved α(t), β(t), b(t) with a fit-versus-variation Pareto front (§6).

It ships everything at once: library, CLI, workbook, bundle, post-fit analyses, plots, Python wheel and wasm
module. There are no feature milestones.

**Out of scope:** integration with PhosKinTime, kinopt-vis, tfopt-vis and phoskintime-models; a web UI; the JAXopt
methods (`lbfgsb`, `projected-gradient`, `non-negative`, `unconstrained`); and every legacy control:
`loss_version = 1`, `legacy_scale`, `ms_alignment = "legacy_position"`, `tf_protein_source = "legacy_first_site"`,
`input4` and `kinopt.inputs.legacy`. A config that asks for any of these is refused, with a message naming the
Python version that still has it.

## 1. The model

One layer has targets k (sites or mRNAs), regulators j (kinases or TFs), edges (k, j) from the network, and for
each regulator its components s ∈ {0} ∪ 𝒮ⱼ: s = 0 is its base series (protein, or a TF's mRNA fallback), s ≥ 1 its
own sites.

```
activity      Aⱼ(t) = Σₛ βⱼₛ(t) · Xⱼₛ(t)
linear pred   zₖ(t) = bₖ(t) + Σ_{j∈𝒦ₖ} αₖⱼ(t) · Aⱼ(t)               (bₖ ≡ 0 without baseline_share)
prediction    ŷₖ(t) = g(zₖ(t)),  g ∈ {none, clip, softplus}
constraints   bₖ(t) + Σⱼ αₖⱼ(t) = 1,  0 ≤ αₖⱼ(t), bₖ(t) ≤ 1;    Σₛ βⱼₛ(t) = 1,  β_lo ≤ βⱼₛ(t) ≤ β_hi
```

In static mode θ(t) = θ for every t. A regulator with a single component has β = 1 by its constraint and is not a
free variable. Weights in reports: α ≥ 0 has no sign. β may be negative and is kept as fitted (it is not a mode of
regulation). The network sign is recorded with the edge and is never used by the fit (TFOpt `WEIGHT_SIGNS`).

### 1.1 Presets

| | `kinopt` | `tfopt` |
|---|---|---|
| Edges | ptmweave `enzyme->site`, sign +1, onto a phospho site; phosphatase and unsigned edges are listed, never fitted | ptmweave `tf->gene` |
| Targets / times | sites, MS times of the data | mRNAs, RNA times of the data |
| Base series Xⱼ₀ | kinase protein row, or the mechanism file's `kinase_drive` (divided by its value at the reference time) | `tf_protein_source = "protein_then_mrna"`: protein row, else mRNA |
| Components on another grid | n/a | MS series aligned to the RNA times `by_time`: the value where the time is shared, else PCHIP over the full MS grid |
| Losses | `base`, `weighted` (default, v2), `softl1`, `cauchy`, `arctan` | 0 MSE, 1 MAE, 2 soft L1, 3 Cauchy, 4 arctan, 5 elastic net (default), 6 Tikhonov |
| Transform default | `none` | `clip` |
| α prior | ptmlink `alpha_prior` + `alpha_prior_strength` | none |
| Scaling | `scaling_method` (`none` default; `min_max`, `log`, `temporal`, `segmented`, … as in the source) | none |
| Missing regulator data | `kinase_data_fallback = drop \| error \| drop_sites`, `estimate_missing_kinases`, `control_protein` | `tf_data_fallback = drop \| error \| drop_targets`, `fill_gaps` |
| Starts | `init_strategy = hybrid` (uniform with p = 0.25, else jitter), `jitter_scale`, `start_seed`, `base_seed`, `n_starts = 64` | x0 decoded from uniform(0.25, 0.75), then uniform with `p_random = 0.3` else jitter `jitter_scale`, projected onto the feasible set; `start_seed`, `seed`, `n_starts = 64` |
| SLSQP accuracy | `1e-12` (`SLSQP_FTOL`) | `tol` (default `1e-10`) |

Every setting of the two `RunConfig` dataclasses (`kinopt/api.py`, `tfopt/api.py`) that is not excluded in §0 is
ported, with its name, default and validation message. The config is read from `config.toml`, or from the study's
`kinopt.toml`/`tfopt.toml`, with the same keys. The source is the authority for every setting this table does not
show.

## 2. Inputs (as the Python tools read them)

- **Study folder** (PhosKinTime CONTRACTS.md sections 1–5, as the tools read it): `data.xlsx` with one sheet per
  layer, the config, `network/` (ptmweave-network/1: `manifest.json`, `nodes.{parquet,csv}`,
  `edges.{parquet,csv}`) and ids. Port `kinopt/inputs/{study,prepare,values,ids,network,prior,drive}.py` and
  `tfopt/processing/{study,prepare,timecols,tfseries,tfdata,map,ids,ptmweave_net,cleanup}.py`.
- **Separate files:** `input1` / `input3` CSV, `network`, `ids`, with `time_unit` (s | min | h → minutes) and
  `value_type` (`linear_fc` as is, `log2_fc` → 2^v, `intensity` / `log2_intensity` against `baseline`).
- Time columns are named by their time. There is no built-in grid. `time_points` / `ms_time_points`, when set, are
  checked against the columns.
- Every dropped row, edge or target and every filled value produces a `Warning` (rule 10), the same events the
  Python tools log or tabulate (`Dropped Kinase Edges`, `excluded_edges`, conditional α).

## 3. Objective (static; the smooth mode sums the same terms over t)

d = observed − prediction, over the fitted targets and the used times.

**kinopt** (`kinopt/local/objfn/minfn.py`; n = number of fitted sites):

| loss | value |
|---|---|
| base | Σ d² / n |
| weighted (v2) | Σ wₜ d² / (n · Σₜ wₜ varₜ), with wₜ = 1/(varₜ + 1e-8) and varₜ the variance over the sites at t; refused if Σₜ wₜ varₜ ≤ 1e-12 |
| softl1 | Σ 2(√(1 + d²/2) − 1) / n |
| cauchy | Σ ln(1 + d²/2) / n |
| arctan | Σ arctan(d²) / n |

**tfopt** (`tfopt/local/objfn/minfn.py`; the mean runs over targets × used RNA times):

| loss | value |
|---|---|
| 0, 5, 6 | mean d² |
| 1 | mean \|d\| |
| 2 | mean 2(√(1 + d²) − 1) |
| 3 | mean ln(1 + d²) |
| 4 | mean arctan(d²) |
| + reg (5) | s · (λ₁ Σ\|β\| + λ₂ Σβ²), with λ₁ = λ₂ = 1e-6 and s = penalty_scale = mean over targets of the variance over time of the observed mRNA |
| + reg (6) | s · λ₁ Σβ² |

The soft-L1 and Cauchy formulas differ between the presets (d²/2 against d²). Keep both as they are.

**Optional penalties, both presets** (`*/local/objfn/penalties.py`). Each is on only when its strength is set:

```
alpha_uniform  λ_α s Σ (α − 1/|𝒦ₖ|)² / n_targets   (a prior mean replaces 1/|𝒦ₖ| where it exists; refused with baseline_share)
beta_uniform   λ_β s Σ (β − 1/|𝒮ⱼ|)² / n_multi     (over regulators with several components)
derivative     λ_d s mean((ẏ − ŷ̇)²) / v            (slopes between successive times, time as a fraction of the span;
                                                    v = mean over targets of the variance of the observed slopes)
alpha_prior    alpha_prior_strength / n_sites · Σ (α − prior)²   (kinopt only; not scaled)
```

s is 1 for kinopt's `weighted` loss, otherwise that preset's penalty scale (see each source).

**Derivatives at the kinks, as JAX 0.12 computes them** (measured 2026-12-28; KinOpt pins `jax<0.13`):

| function | derivative at the kink |
|---|---|
| `clip(z, 0)` | **0.5** at z = 0 |
| `abs(d)` | **1.0** at d = 0 |
| softplus `logaddexp(0, z)` | σ(z) |

### 3.1 Gradient (analytic; checked against num-dual and finite differences, A2)

Let ρ(d) be the per-point loss and c its normaliser. With rₖ(t) = −ρ′(dₖ(t)) · g′(zₖ(t)) / c (times wₜ for
`weighted`), plus the derivative penalty's contribution Dᵀ(…) through the slope operator:

```
∂/∂αₖⱼ = Σₜ rₖ(t) Aⱼ(t)          ∂/∂bₖ = Σₜ rₖ(t)
uⱼ(t)  = Σ_{k: j∈𝒦ₖ} rₖ(t) αₖⱼ   (adjoint of the activity)
∂/∂βⱼₛ = Σₜ uⱼ(t) Xⱼₛ(t)
```

Penalty gradients are added in closed form. Forward and backward passes are two sparse row products (§7). In smooth
mode, drop the Σₜ: each gradient entry is per t.

## 4. Static solve

- **Solver:** basin 4.2 `Slsqp` (Kraft's Han–Powell SLSQP, the algorithm SciPy uses) on `Vec<f64>`, with bounds
  and the linear equalities as a `LinearBlock`, `with_absolute_accuracy_tolerance(acc)` and `max_iter(20000)`.
  Measured 2026-12-28 (`tests/basin_slsqp.rs`): at 1e-12 basin reaches SciPy's point; at its default 1e-6 it stops
  at a non-KKT point. **basin's equality multipliers are −SciPy's**; convert them once, at the boundary.
- **Starts:** the preset's strategy (§1.1) with our own RNG: SplitMix64 keyed by (seed, start), Box–Muller with
  libm, as phoskintime-core `pkt-fit/src/rng.rs`. The streams differ from NumPy's; that is accepted (owner,
  2026-12-28).
- **Per start:** success, objective, constraint violation (Σ squared equality residuals + squared bound
  violations), maxcv, and a KKT verdict with the solver's multipliers (stationarity, primal feasibility, bound
  multipliers, complementary slackness), ported from `*/optimality/kkt_diagnostics.py` with its tolerances
  (`CONSTRAINT_TOL`, `ACCEPT_RESIDUAL = 1e-10`, …).
- **Accepted** = success ∧ maxcv ≤ ACCEPT_RESIDUAL ∧ KKT passed. **Selected** = the preset's rule (prefer
  feasible, then the best objective; ties as in the source).
- **Parallel:** rayon over starts. Each start is sequential, so results are bit-identical for any thread count
  (A5).

## 5. Outputs (static)

- **Workbook** (rust_xlsxwriter), with the sheets, columns and row order of the Python tool:
  - kinopt: Observed, Estimated, Residuals, Alpha Values, Beta Values, Summary, KKT, KKT Multipliers, Prediction
    Check, Dropped Kinase Edges, Metadata;
  - tfopt: Observed, Estimated, Residuals, Alpha Values, Beta Values, Optimization Results, KKT Diagnostics, KKT
    Multipliers, Prediction Check, Entities, Metadata.
- **Run bundle** `<run>.kinopt.zip` / `<run>.tfopt.zip`, in the layout of **contract 1.2**:
  - copy `bundle/contract/1.2/{tables.json,manifest.schema.json}` from each sdist into
    `crates/ptmweight-core/contract/{kinopt,tfopt}/1.2/` and drive the writer from them;
  - tables as parquet (snappy), the `resim` tables and `multistart_params` array, and the manifest with sha256s;
  - `producer` records ptmweight (`kinopt_version` / `tfopt_version` = `"ptmweight <ver>"`, plus
    `bundle_writer_version`);
  - zip entries carry the zip epoch, so the bytes don't depend on the clock (as in alignwave);
  - a bundle passes the Python tool's own `check_bundle` (A6).
- `run_config.json` and `config_resolved.json` as the tools write them.
- **Network exports** (added by the owner 2026-12-28; ptmweight's own, no Python counterpart), written by every run
  of both presets and both modes from the fitted α, β, b and the series, by plain string writers (no crate):
  - `<run>.sbml`: SBML L3V1 core. Parameters `X_*` (series, `constant="false"`, the series in the annotation),
    `alpha_*`, `beta_*`, `b_*` (`constant="true"`); assignment rules A_j = Σ β·X, z_k = b_k + Σ α·A,
    y_k = g(z_k). α = 0 is kept. Annotation (namespace `ptmweight`): the network sign; α(t), β(t) in smooth mode;
  - `<run>.qual/`: TabularQual CSVs (Species, Transitions with `Rule=FALSE`, Interactions), which TabularQual turns
    into SBML-qual; edges component → activity signed by β, activity → target positive; α = 0 edges left out;
  - `<run>.sbgn`: SBGN-ML Activity Flow (libsbgn 0.3), the same two-layer graph on a fixed grid, weights in
    `<extension>`;
  - qual and AF carry the graph and signs only; numbers live in core. Ids follow SId; a changed id is a Warning.

## 6. Smooth mode (time-resolved)

Setting `weight_time_mode = "static" | "smooth"` (default `static`), plus:

- `weight_time_metric = "log1p" | "linear"` (default `log1p`: τ = ln(1 + t/t₁), t₁ the first time after the
  first, rule S5 below; `linear`: τ = t);
- `weight_time_vary = "alpha" | "alpha_beta"` (default `alpha`: β is shared over t);
- `weight_time_select = "cv" | "knee"` (default `cv`).
- `weight_time_variation = "l2" | "l1"` (default `l2`; owner decision R108, `docs/l1-variation.md`): `l1` measures
  variation by F_α¹ = Σ |αₖⱼ(tₘ₊₁) − αₖⱼ(tₘ)|/Δτₘ (b included) and F_β¹ likewise, its proximal step computed by
  accelerated Chambolle–Pock (ACCEPTANCE amendment 10). Built in phases: until phase 2 a smooth run with `l1` is
  refused with a message saying so.

Refused with a reason for:

- fewer than 4 time points;
- `tfopt` loss 1 (MAE), which is nonsmooth in the residual.

Loss 5's L1 term is handled by the proximal step below.

**Why a front.** Without coupling, the problem splits into one independent fit per time point, with more free
weights than data points per t. The fit goes to ≈ 0 and the weights become arbitrary. The derivative penalty
couples the predictions, not the weights, so it doesn't fix this. The uniform penalties pull toward 1/|𝒦|, not
toward the static solution.

**Variation measures**, with Δτₘ = τₘ₊₁ − τₘ:

```
F_α = Σ_{k,j} Σₘ ((αₖⱼ(tₘ₊₁) − αₖⱼ(tₘ)) / Δτₘ)²    (b included)
F_β = Σ_{j,s} Σₘ ((βⱼₛ(tₘ₊₁) − βⱼₛ(tₘ)) / Δτₘ)²
```

**Solver: proximal spectral projected gradient** (Birgin–Martínez–Raydan SPG with a Barzilai–Borwein step clipped
to [1e-30, 1e30] and a non-monotone line search with memory M = 10, in proximal form for loss 5's L1 term),
minimising Φ_λ = F_fit + λ_α F_α + λ_β F_β:

- **One exact projection serves every block**: argmin ½‖x − v‖² subject to Σx = 1, lo ≤ x ≤ hi gives
  xᵢ = clip(vᵢ − τ, lo, hi). Find τ exactly from the sorted breakpoints {vᵢ − lo, vᵢ − hi}. Use it for α ∪ {b}
  (lo = 0, hi = 1) and for each β block (β_lo, β_hi). With an L1 weight c the prox-projection is
  xᵢ = clip(soft(vᵢ − τ, c), lo, hi). It is still monotone in τ and found the same way. Refuse a block where
  n·lo > 1 or n·hi < 1.
- **Stop** when ‖P(θ − ∇Φ) − θ‖∞ ≤ `SPG_PG_TOL` (ACCEPTANCE). That is the KKT test of a projected problem.
- **Projected Newton refinement** (owner decision R65, 2026-12-29). Where SPG reaches its iteration limit without
  the stop (ill-conditioned points: λ̂ far from 1, or λ̂_α/λ̂_β far from 1), a two-metric projected Newton method
  (Bertsekas 1982; Gafni and Bertsekas 1984) continues from SPG's iterate. Per iteration: the ε-active set (a
  coordinate within ε = min(1e-3, ‖P(θ − ∇Φ) − θ‖∞) of a bound with its gradient pointing outward) is held fixed;
  on the free coordinates, restricted to the null space of each block's sum constraint, the Newton system
  (∇²F_fit + λ_α∇²F_α + λ_β∇²F_β) d = −g is solved by preconditioned conjugate gradients (at most the number of free
  coordinates, relative residual 1e-10), with the exact quadratic Hessians, Hessian-vector products of F_fit by
  central differences of the analytic gradient (step 1e-5·max(1, ‖θ‖∞)), the preconditioner the exact
  λ_α∇²F_α + λ_β∇²F_β plus the diagonal of a Gauss-Newton fit term, and a fallback to −g when CG meets negative
  curvature; then a projected Armijo search along the arc P(θ + s·d), s = 1, ½, …, on S3's exact differences. At
  most 200 iterations; the stop is the same test as SPG's. Deterministic, scalar code over the existing gradient
  kernels (no new SIMD kernel). The common-shift step and the λ-relative stop apply as for SPG.
  **Orthant projection at the L1 kink** (owner decision R87, 2026-12-29). The Newton model treats Σ c|β| as smooth,
  which fails where β entries sit at the kink. On a block with an L1 weight c > 0, each free entry takes the orthant
  ξ = sign(β), or for β = 0 the sign of −(the minimum-norm subgradient of Φ in that entry); an entry with β = 0 whose
  subgradient contains 0 is held active at 0. The Newton system uses the gradient with c·ξ in place of the L1
  subgradient, and the Armijo arc is P_ξ(θ + s·d), the exact projection onto box ∩ sum ∩ orthant (the orthant as
  one more bound per entry: [0, hi] for ξ = +1, [lo, 0] for ξ = −1; OWL-QN, Andrew and Gao 2007; owner decision R89).
  An entry within ε of the kink whose Newton step leaves its orthant is held at 0 and the system re-solved. The
  Armijo test is on S3's exact ΔΦ, L1 term included. An L1 entry is at the kink when |β| ≤ ε_mach·max(1, ‖θ‖∞)
  after the projection (owner decision R91); this one test is used by the ε-active set, the multipliers below and
  A14's free set.
- **Common-shift step** (owner amendment, 2026-12-29): SPG alternates with an SPG run on the shift d that moves
  a time-varying block by the same amount at every t (θ(t) ← θ(t) + d). F_α and F_β do not change along it, so
  its step is not pinned near 1/λ. Its feasible set is Σd = 0, lo − minₜ θ(t) ≤ d ≤ hi − maxₜ θ(t): the same
  exact projection with per-coordinate bounds; for β with an L1 weight c, the prox of Σₜ c|β(t) + d| under Σd = 0,
  found by the same monotone breakpoint search. Its gradient is Σₜ ∇_θ(t) Φ.
- **λ-relative stop at polished points** (owner amendment, 2026-12-29): where the polish and its multiplier
  check will run, SPG stops at ‖P(θ − ∇Φ) − θ‖∞ ≤ min(`SPG_PG_TOL`, 1e-5·λ·‖∇(F_α + F_β)‖∞), so that the
  multiplier is resolved to better than 1e-4·λ. The A9 tolerances are unchanged.

**Scale-free rules** (owner decision R47, 2026-12-29). No rule of the smooth mode may depend on the size of the
data, the time unit or the spacing of the time design. They replace the earlier fixed λ grid relative to F_static,
the fixed and trend gap triggers (R45) and the 1-minute reference of `log1p`.

- **S1, dimensionless λ.** λ = λ̂·C_fit/C_α (and λ_β = λ̂_β·C_fit/C_β), where C_α (C_β) is the largest eigenvalue
  of ∇²F_α (∇²F_β) restricted to the tangent space of the constraints (exact: F_α is quadratic), and C_fit the
  largest eigenvalue of ∇²F_fit at the static point restricted to the same space, by power iteration (at most 50
  steps, relative change ≤ 1e-6) on Hessian-vector products from central differences of the analytic gradient,
  started from a fixed vector (deterministic). λ̂ = 1: the smoothing term is as stiff as the fit. Reported λ and
  λ̂ both. C_fit = 0 or C_α = 0 is S6's case.
- **S2, adaptive front.** Coordinates normalised by the front's own ends: u = (F_fit − F_free)/(F_static − F_free),
  v_α = F_α/F_α,free (v_β likewise), where "free" is the point at λ̂_min (`weight_time_lambda_range`, default
  [1e-6, 1e6], the lower end). Start from λ = ∞ (the static point, A7), λ̂ = 1 and λ̂_min. Between neighbours whose
  normalised distance exceeds `weight_time_front_tol` (default 0.02), insert the point at the geometric mean of
  their λ̂ (towards λ = ∞: λ̂ ×10 steps up to λ̂_max). When the λ̂ of two neighbours differ by less than a factor
  1 + 1e-3 and their distance still exceeds the tolerance, the penalty path jumps there (a non-convex part): fill
  it with ε-constraint solves at evenly spaced ε between them (augmented Lagrangian, SPG inner), until the distance
  is within the tolerance. At most `weight_time_max_points` points (default 128; 2500 for the 2-D front; owner decision R64, 2026-12-29, so
  that the cap is a safeguard at `weight_time_front_tol` = 0.02, not the usual stop); reaching it
  is reported. The order of insertion is fixed by the front, not by thread timing (A5). 2-D front (R36): the same
  rule on rectangles of (λ̂_α, λ̂_β), a rectangle split when an edge exceeds the tolerance in (u, v_α, v_β).
  Every point is a KKT point of `min F_fit s.t. F_α ≤ ε_α (, F_β ≤ ε_β)` with multipliers equal to (λ_α, λ_β).
  **Ends and dominated points** (owner decision R66, 2026-12-29): F_fit is non-convex (bilinear in α and β), so a
  point can land in a poorer local minimum than a neighbour that carries larger penalties. After the front is built,
  every point dominated by a computed neighbour (the neighbour has F_fit lower and F_α, F_β no higher, or, for an end,
  any point fits better than it) is solved again warm-started from that neighbour; the better solution of the two (by
  Φ at the point's λ) is kept, u and v are recomputed and S2's distances re-checked. Repeat until no point is
  dominated or each has been re-solved twice; a point still dominated then is reported in `Front.warnings`.
  Each point is warm-started from its nearest computed neighbour, plus `weight_time_starts` (default 4) perturbed
  starts. On problems with at most `weight_time_polish_max_vars` variables (default 2000), the selected point is
  polished with basin SLSQP on the ε form (A9).
  **Multipliers from the point** (owner decision R86, 2026-12-29). A9's multipliers (μ_α, μ_β) are computed at the
  converged point itself: on the free coordinates (those that P(θ − ∇Φ) leaves off their bounds and, for L1
  entries, off the kink by R91's test), with each block's sum constraint projected out, μ minimises the ∞-norm of
  the residual of ∇F_fit + μ_α∇F_α + μ_β∇F_β = 0 (a Chebyshev fit: a linear programme in 1 or 2 unknowns, solved
  exactly; owner decision R90); that residual is reported and must be at most max(SPG_PG_TOL, PG_FLOOR). The SLSQP polish no
  longer supplies the multipliers: it checks that the point is a local optimum of the ε problem, i.e. it must not
  lower F_fit by more than its own accuracy or move θ by more than 1e-6·max(1, ‖θ‖∞). SLSQP's multipliers are
  reported beside them. (Measured on branch smooth-2d-front 54c60bb: SLSQP's multipliers leave a stationarity
  residual 10³–10⁷ times the point's, and a tighter SLSQP accuracy did not change them.)
- **S3, line search on differences.** The non-monotone test compares Φ values as offsets from a reference point,
  each step's ΔΦ = Φ(θ + d) − Φ(θ) computed as a sum of per-term differences without forming Φ: for each residual
  ρ(r′) − ρ(r) in a form that does not cancel (square: (r′ − r)(r′ + r); the others by their exact difference
  identities), r′ − r from the prediction difference computed the same way through g, and the quadratic terms as
  Δ(2x + Δ). Its precision follows the size of the change, not of Φ. Scalar and SIMD kernels, bit-identical (A4).
- **S4, tolerances on the problem's own scale.** SPG_PG_TOL = 1e-9·max(S, ‖∇Φ‖∞) with S = ‖∇F_fit(θ_static)‖∞
  (F_static if that is 0, 1 only if both are 0), replacing the absolute 1 (ACCEPTANCE amendment 6). PG_FLOOR
  (amendment 5) and the multiplier rule are already scale-free.
- **S5, time reference from the data.** `log1p`: τ = ln(1 + t/t₁), t₁ the smallest positive time difference from
  the first time (t₁ > 0 always; times after sorting). Changing the time unit or scaling the design by a constant
  leaves τ unchanged.
- **S6, structural pre-check.** Before any solve, count the directions that can vary over t: Σ (size − 1) over the
  time-varying blocks, less the coordinates fixed by their bounds (lo = hi). If there are none, or C_fit = 0 or
  C_α = 0, the front is the static point alone, with a Warning in the manifest saying why; no solve is run.
- **S7, refined numerics (opt-in, R107; owner's go-ahead 2026-12-29, "under a different mode", default unchanged
  until the owner confirms it).** `weight_time_numerics = "standard"` (default) or `"refined"`. Refined adds four
  steps to the front, none to the static tables (those keep SLSQP's θ):
  (1) the front starts from θ_static polished by SPG on the common shift at λ = 0 until pg ≤ 1e-14·‖∇F(θ_static)‖∞
  (SLSQP stops on F, which leaves θ uncertain to about √ε; the front, its scales and A7's λ = ∞ point use the
  polished θ);
  (2) a new path point is warm-started from each point around it, not only the nearest (1-D: both ends of the
  bisected pair; 2-D: the four nearest corners), so that where two minima of Φ_λ coexist it takes the one of
  lower Φ;
  (3) after each batch of new points (1-D: after refinement, then refinement again; 2-D: after each batch of corners,
  before the next split decision), every affected point is re-solved from each neighbour's Θ and keeps the lowest
  Φ when it is lower by more than SELECT_REL, repeated over the neighbours of the points that changed;
  (4) a last pass refines every point by projected Newton at its λ until its line search fails, kept when pg falls
  and Φ does not rise beyond 1e-14 relative (minima of small curvature, which SPG's stop resolves to tol/curvature).
  The default path is bit-identical to the standard mode's (A14 rerun).

`weight_time_lambda_grid` and `weight_time_gap` are withdrawn: a config that sets them is refused with a message
naming their replacements (`weight_time_lambda_range`, `weight_time_front_tol`).

**Selection:**

- `cv`: leave out one **interior** time at a time; refit at each λ of the front; predict the left-out values with the
  weights interpolated piecewise-linearly in τ (this keeps the simplex); score with the preset's loss; take the λ
  with the lowest mean score.
- `knee`: Kneedle (Satopää et al. 2011) on the normalised (F_α, F_fit) curve.

The manifest records the rule and the chosen point.

**Uncertainty:** the band at each (edge, t) is min/max over the accepted starts of the chosen point. Accepted =
projected-gradient KKT passed ∧ Φ within `BAND_REL` of the best. Report the per-edge total variation and max |Δα|.

**Outputs (additive, contract 1.3):**

- 1.2 tables unchanged, holding the static (λ = ∞) solution;
- `edge_weights_t` (edge × t: `alpha`, `alpha_lo`, `alpha_hi`, `baseline_share`, `conditional`);
- `regulator_weights_t` (regulator × component × t: `beta`, band, `beta_status`);
- `pareto_front` (point: `lambda_alpha`, `lambda_beta`, `eps_alpha`, `eps_beta`, `F_fit`, `F_alpha`, `F_beta`,
  `kkt_passed`, `cv_score`, `selected`, `source = path | gap_fill`);
- `edge_variation`.

Matching workbook sheets: Alpha(t), Beta(t), Pareto Front, Edge Variation. Write `contract/{kinopt,tfopt}/1.3/` as
1.2 plus these tables, and reading 1.2 must still work.

**Figures (feature `plots`; owner's decision 2026-12-29, R103):** a smooth run adds embeddings by PCA, t-SNE and
UMAP (`raso-pca`, `raso-tsne`, `raso-umap`, without rayon, seeded with 0), next to the static figures:

- `smooth_edge_trajectories_{pca,tsne,umap}`: one point per edge, its reported α(t) centred over time, coloured by
  regulator;
- `smooth_front_theta_{pca,tsne,umap}`: one point per front point (its whole Θ), coloured by log₁₀ λ̂_α, the chosen
  point and the static point marked, joined in λ order on a 1-D front;
- `smooth_obs_vs_est_{pca,tsne,umap}`: per target its observed, static-estimated and smooth-estimated series, the
  static and smooth estimates joined;
- `<target>_alpha_path_pca`: per target with two or more edges, its α vector at each time on its first two
  principal components, a time-ordered path, the static α marked (PCA only: about T points per target).

**Direct smooth figures (feature `plots`; owner's decision 2027-01-02):** next to the embeddings, both presets,
drawn from the smooth output tables; ptmweight's own layout and style; `[plots] top_n` caps ranked figures:

- `smooth_front_tradeoff`: 1-D front: F_fit against the roughness (F_α, or F_β when only β varies), one point per
  front point, the selected and static points marked; 2-D front: the points on λ̂_α × λ̂_β (log scale, λ = ∞ at the
  edge), coloured by F_fit;
- `smooth_selection`: `cv_score` against λ̂ with the selected point marked and the rule (`select`) in the title; a
  2-D front: a heat map of `cv_score` over the λ grid; no cross-validation gives "no data";
- `smooth_front_variation`: per front point the number of edges whose α(t) varies and their total variation, against
  λ̂, the selected point marked;
- `<target>_alpha_t`: per target, a panel with one line per regulator's α(t) at the selected point, its band
  shaded, the static α dashed (small multiples over targets in `smooth_alpha_t_panels`);
- `smooth_alpha_t_heatmap`: edges (grouped by target) × time, colour α(t) − static α on a diverging scale;
- `smooth_beta_t`: per regulator component its β(t) at the selected point, with the β bounds shaded;
- `smooth_top_varying_edges`: the top_n edges by total variation of α(t);
- `<target>_smooth_fit`: per target the observed series and the static and selected estimates over time;
- `smooth_fit_gain`: the top_n targets by fit-error drop from static to selected;
- `smooth_obs_vs_est`: observed against estimated for the static and selected fits, in two colours, with y = x.

A TFOpt smooth run also draws the ten TFOpt readout figures (§9) from the static fit (λ = ∞), each titled "static
fit (λ = ∞)": readout tables at the selected point are not defined.

Data that do not vary (max − min ≤ 1e-9·max(1, max|v|) in every column) give the figure "no variation"; too few
rows (PCA 3, t-SNE and UMAP 5) or a failed embedding give "no data". KinOpt targets are labelled `<gene>_<psite>`
and filed by `organize_output_files`; TFOpt's are flat.

**Interpretation note (goes in the docs):** the model is algebraic, with no delays or decay. Part of any α(t)
variation may be missing kinetics. Cross-validation reduces this but doesn't remove it.

## 7. Kernels and SIMD

**Layout:** every series is a row of T values padded with zeros to a multiple of **W = 4**, in one contiguous
`Vec<f64>` per matrix. Sparse structure is CSR over (target → edges) and (regulator → components). Padded entries
are masked out of every loss and penalty. Inputs are checked finite before any kernel runs.

**The hot operations** (one set for both modes; static broadcasts a scalar weight, smooth uses a per-t weight row):

1. `act`: Aⱼ = Σₛ βⱼₛ ⊙ Xⱼₛ
2. `pred`: zₖ = bₖ + Σⱼ αₖⱼ ⊙ Aⱼ, then g
3. `resid`: d, ρ, ρ′, g′ → r
4. `back_alpha`: Σₜ r·A (static) or r ⊙ A (smooth)
5. `back_u`: uⱼ = Σₖ αₖⱼ ⊙ rₖ
6. `back_beta`: Σₜ u·X or u ⊙ X

**Implementations:** `scalar` (the reference), `avx2` (`core::arch::x86_64`, `#[target_feature(enable = "avx2")]`,
f64x4), `neon` (2 × float64x2), `simd128` (2 × f64x2). Runtime dispatch with `is_x86_feature_detected!("avx2")`;
`--kernel scalar|avx2|neon|simd128|auto`, recorded in the manifest.

**Bit-identity (A4):**

- element-wise operations are identical by IEEE 754;
- every reduction over t uses **4 accumulators by t mod 4 in every implementation**, the scalar reference
  included, combined as (s₀ + s₁) + (s₂ + s₃);
- reductions over rows run sequentially in row order;
- no FMA, no `mul_add`, no fast-math;
- `ln`, `exp`, `atan` and `log1p` are libm scalars, applied per lane; `sqrt` may be SIMD (it is exact).

So scalar = AVX2 = NEON = simd128 bit for bit, and native = wasm.

**Allocation:** none in the hot loop; one workspace per thread.

## 8. Crates (chosen 2026-12-28; versions are what resolved and built that day)

| Purpose | Crate | Notes |
|---|---|---|
| Static solver | `basin 4.2` (no features, Vec backend) | SLSQP; multipliers exposed; pure Rust; wasm |
| Maths | `libm 0.2` | same bits on every target |
| Config / JSON | `toml 1`, `serde 1`, `serde_json 1` (`float_roundtrip`) | |
| Inputs | `calamine 0.41`, `csv 1`, `parquet 60` + `arrow-array` / `arrow-schema 60` (`arrow`, `snap`) | all build for wasm32 (checked) |
| Outputs | `rust_xlsxwriter 0.107`, `zip 9` (`deflate-flate2`), `sha2 0.11` | wasm32 checked |
| Plots | `charton 0.10`, `svg2pdf 0.13`, `resvg 0.45` (feature `plots`) | alignwave's set; embedded font |
| Smooth embeddings | `raso-pca 0.2`, `raso-tsne 0.2`, `raso-umap 0.2`, `ndarray 0.16` (feature `plots`) | MIT; no rayon (R103) |
| Parallel | `rayon 1` (feature `native`) | wasm: a JS Web Worker pool, one start or fold per job |
| CLI | `clap 4`, `indicatif 0.18` | |
| Python | `pyo3 0.30` (abi3-py311), `numpy 0.30`, maturin | own workspace, as pkt-py |
| wasm | `wasm-bindgen =0.2.131`, `serde-wasm-bindgen 0.6` | pin the CLI to the same version |
| Tests / benches | `num-dual 0.16`, `proptest 1`, `criterion 0.5`, `wasm-bindgen-test` | criterion 0.5, not 0.8 (alignwave: aarch64 check) |

**Rejected:**

- faer: not needed, since basin's SLSQP has its own dense code;
- nlopt: C, no wasm;
- ripopt: EPL-2.0;
- clarabel: convex only;
- polars: heavy, awkward in wasm;
- pulp / wide / `std::simd`: rule 8 wants explicit kernels with a fixed reduction order;
- Enzyme: nightly, no wasm.

**Hand-written:** kernels, projections, SPG, KKT, RNG, Kneedle, PCHIP (SciPy `PchipInterpolator`'s algorithm, end
conditions included: TFOpt `prepare`/`tfseries` and KinOpt `drive` use it; A1 checks it against SciPy), discrete Fréchet.

## 9. Front ends

- **CLI** `ptmweight`:
  - `ptmweight kinopt run <config.toml>`, `ptmweight tfopt run <config.toml>`;
  - `ptmweight kinopt example <dir>` / `ptmweight tfopt example <dir>` (the same invented examples as the Python
    `example` commands);
  - `ptmweight check-bundle <zip>`;
  - `--threads`, `--kernel`, `--no-plots`, `--no-bundle`.
  - `ptmweight kinopt validate <config.toml>` / `ptmweight tfopt validate <config.toml>` (owner's decision
    2027-01-02): read and check the inputs as `run` does, without fitting; print the Python tool's `validate` checks
    in its order, with its statuses and wording (`[status ] check (count): detail`); exit 0 when no check is an
    error, 1 otherwise;
  - `ptmweight kinopt entities [--input1] [--input2] [-o entities.csv]` and `ptmweight tfopt ids-input [study]
    [--input1] [--input3] [--input4] [--out]` (owner's decision 2027-01-02): the entity table for `ptmweave map`,
    with the rows, columns and next-step line of KinOpt's `entities` and TFOpt's `ids-input`.
- **TFOpt readout figures** (feature `plots`; owner's decision 2027-01-02): a TFOpt run with plots on also draws the
  ten figures of TFOpt's `tfopt figures`, with their logic and purpose, from the run's own readout tables
  (regulatory_load, target_dominant_regulators, knockout_effects, edge_contributions, fit_quality): TF regulatory
  load ranking, breadth versus load, β bound pressure versus load, activating and suppressing components, target
  dominance distribution, target sensitivity, knockout distribution, observed versus estimated AUC, and the TF →
  target networks by contribution sign and by knockout sign. Layout and style are ptmweight's own (not a copy of
  TFOpt's matplotlib figures). Ranked figures show the top `[plots] top_n` entries (default 25, at least 1). A
  smooth run draws them from its static fit (λ = ∞) and says so in each title (owner 2027-01-02: readout tables at
  the selected point are not defined); `--no-plots` turns them off.
- **Progress:** one `ProgressEvent` stream (stage, start i/n, front point i/n), shown with indicatif in the CLI and
  forwarded to Python callbacks and the wasm worker.
- **Python** `ptmweight`: `KinOpt.from_config(path).run()`, `TFOpt.from_study(path).run()`, returning a result
  with `.alpha`, `.beta`, `.estimated`, `.front` as NumPy arrays or dicts of columns, and `.write(results_dir)`. No
  pandas dependency.
- **wasm** `ptmweight-wasm`:
  - takes input bytes (xlsx, csv, parquet, toml) and returns bundle and workbook bytes, with no file system and no
    network;
  - jobs per start, CV fold or front point go to a worker pool driven from JS, with a small `worker-pool.js` and a
    Node test;
  - the UI thread never runs a fit.

## 10. Correctness strategy

1. Parse parity: the matrices built from a reference study equal the Python tool's (via its Observed sheet and
   edge list).
2. Objective parity at fixed points: the Rust objective at Python's selected x (read from its workbook) and at
   random feasible points (A1).
3. Gradient checks (A2). 4. Kernel bit-identity (A4). 5. Same optimum on the reference studies (A3).
6. Bundle check by the Python `check_bundle` (A6). 7. Smooth mode: λ = ∞ reproduces static exactly (A7);
   synthetic recovery of a known α(t) (A8); projection properties (A10).

Reference studies are the owner's (e.g. `~/Documents/pipeline-inputs/` and the phoskintime-studies folders). The
agent asks the owner for their paths and never copies them into the repo.

## 11. Licence and credit

BSD-3-Clause. LICENSE carries "Copyright (c) 2025-2026, Abhinav Mishra" and, for the TFOpt-derived parts,
"Copyright (c) 2025-2026, Philomina Lillie Normann and Abhinav Mishra". The README credits TFOpt's original core
implementation by Philomina Lillie Normann (as TFOpt's `minfn.py` does); any further credit is the owner's to word.
