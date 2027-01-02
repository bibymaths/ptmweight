# PROGRESS

## Handoff (2027-01-02)
State: 0.1.0 released (tag v0.1.0 at 5267180; GitHub release, PyPI `ptmweight`, crates.io `ptmweight-core` and
`ptmweight-cli`; docs at bibymaths.github.io/ptmweight). On `develop` since: A14's selected-point part (R118), the L1
round end (R119), ptmcurve bundles as a TFOpt study source (R120). Open:
1. Owner: the gene symbol of an accession whose later rows have none (R120, Open questions): A0 tfopt fails 11 of
   151 checks on it, all in the bundle cases.
2. A14 (standard, refined, L1, refined L1) rerun with the selected-point part (R118); A8-L1 running.
3. The A14 failures (#2) and the slow TFOpt 2-D loss-0 fronts (R115-R117): open-ended.
4. CI wheel-job exit abort (#3): not reproduced; the core-dump loop stays.
5. Not ported, outside the spec (owner's call): the Python tools' other subcommands (validate, bundle, entities /
   ids-input, convert-input2/4, readout, figures, network, similarity, diagram, app), t-SNE / PCA (R29).
6. Proposed to PhosKinTime (2026-12-30), not built: `time_index`, `t1`, `time_unit`, `interpolation`.

## Now
Task 1 (model and config): `config` (both `RunConfig`s, smooth settings, §0 refusals) and `problem` (padded rows,
CSR) done with tests.
Task 2 (inputs): 2a kinopt and 2b tfopt merged (A0 pass for both). PCHIP done (A1-pchip pass). Both read ptmcurve
bundles (formats 2 and 3) as a study layer's source (tfopt: R120).
Task 3 (objective, scalar): objective + analytic gradient done; A2 num-dual pass; A1 waits for task 2.
Task 4 (kernels): avx2, neon, simd128 + dispatch; A4 avx2 and simd128 pass, neon compiled only (not run).
Task 5 (static solve): RNG, geometry, starts of both presets, basin SLSQP per start, KKT, acceptance, selection,
tfopt polish, rayon; unit tests pass, A5 threads part (fixtures) pass. A3 waits for task 2 (inputs).
Task 6 (outputs): done for both presets (`out::kinopt::write_results`, `out::tfopt::write_results`): workbooks,
run_config.json, multistart files, TFOpt's diagnostics.json and unresolved_entities.csv, network exports, bundles
1.2. A6 pass (8 cases, tampered copies fail).
Task 7 (analyses): done. KinOpt's 16 and TFOpt's 12 analysis tables are in the bundles; `missing` lists only
`logs`. Value checks (the tools' own analysis functions on ptmweight's runs, 1e-9 relative):
`gates/analysis_kinopt.py` pass (16/16 tables, max rel diff 0, all 4 cases, ties stable: R25);
`gates/analysis_tfopt.py` pass (all 4 cases; `reconstruction_max_error`, a residual, also within 1e-12 absolute:
owner's decision, as one target is 2.2e-16 in TFOpt's glibc softplus vs 0 in ours).
Task 8 (plots): done for both presets behind the `plots` feature (R29, R31, R33): KinOpt 188 and TFOpt 92
figure names on Pinto2023, identical to the references' PNG lists minus t-SNE / PCA; goldens per kind;
inherited mistakes corrected (R32). PNG output waits for the CLI's `--png` (task 10).
Task 9 (smooth): 9a, 9b, 9c done (R30, R34, R35): time-resolved kernels (A4 avx2, simd128, neon under QEMU
pass), smooth objective (A2-style checks pass), proximal SPG with the common-shift step, continuation front, gap
fill, polish; A7 pass; A9 pass on the fixtures, fail on Pinto2023 tfopt (3 of 23 points, double-precision floors,
open). 2-D front merged (R82-R92). 9d selection (CV, knee, bands: R93-R96), 9f A8 (fail on the R97 layer; pass on the R104 layer, R104-R105) and 9e contract
1.3 in the run path (R98-R101; A6 pass with 2 smooth cases) done.
Task 10: CLI (R37-R44; A6 checker and A13 pass), Python wheel and wasm (A5 wasm pass) done; released as 0.1.0.

## Rulings (decisions the spec does not make)
- R1 (task 1): an unknown key in a settings table gives a `Warning` (`unknown_setting`); KinOpt's `load_config`
  ignores it silently. Rule 10. Cost if wrong: a warning line too many.
- R2 (task 1): unknown `scaling_method` and `init_strategy` values are refused (KinOpt does not check them: an
  unknown scaling leaves the data unscaled, an unknown strategy samples as `jitter`). Rule 10. Cost if wrong: a
  config KinOpt runs is refused by ptmweight.
- R3 (task 1): settings of the wrong type are refused with `<name> must be <type>, got <repr>` (Python has no
  message of its own there).
- R4 (task 1): tfopt `allow_nonsmooth` is read and recorded but has no effect: it only applies to TFOpt's JAXopt
  methods, which are out of scope (§0).
- R6 (task 3): the reductions over targets of the loss sum are sequential; Python's JAX order differs (A1 is a
  tolerance, not bits).
- R7 (task 4): the kernels differ only in five primitives (mul, axpy, dot4, sum4, resid for ρ = d²); the other
  losses and the transforms are per-lane scalar code shared by every kernel (spec §7 allows libm per lane).
- R8 (task 4): proptest and num-dual are native-only dev-dependencies; wasm tests use wasm-bindgen-test.
- R9 (task 5): KinOpt's estimated KKT multipliers (`lsq_linear` BVLS) are computed with TFOpt's per-group
  bisection: the equality groups are disjoint, so both solve the same separable least-squares problem. Cost if
  wrong: a round-off difference in a stationarity residual near 1e-5.
- R10 (task 5): the last selection key of both tools is the run time of a start; it is replaced by the start order
  (KinOpt: lowest start id; TFOpt: stable sort, and the polish run replaces the best start only if strictly better).
  Python differs only on exact ties of every other key; ours is deterministic (A5).
- R11 (task 5): the β fixed at 1 (single-component regulators, the baseline) are parameters in Python; their
  gradient enters ‖∇f‖∞, the KKT stationarity scale (`Objective::fixed_grad_inf`). Their own equality rows are not
  modelled: with the solver's or estimated multipliers their residual is 0 in exact arithmetic.
- R12 (task 5): per-start messages use SciPy 1.18's SLSQP exit texts, mapped from basin's termination and
  `SlsqpFailure`; a non-finite evaluation, which SciPy has no text for, reads "Non-finite objective, gradient or
  model value".
- R13 (task 5): RNG streams: the reference vector from (`start_seed`, [0, 0, 0, 0]), start i from (`base_seed` or
  `seed`, [1, i, 0, 0]); TFOpt draws its starts from one sequential stream, ours are keyed per start (parallel,
  same distribution).
- R14 (task 5): TFOpt refuses groups that cannot reach their sum within the bounds ("Infeasible group sum under
  configured bounds"); KinOpt does not check, so `Geometry::check_sums` is called for tfopt only.
- R15 (task 9a): the L1 prox-projection (c > 0) is not a QP; the split form x = p − n that basin SLSQP can solve
  has a singular Hessian along p + n and reaches only ~4e-6. Its A10 reference is an independent 200-step bisection
  on τ (≤ 1e-12); the split-form SLSQP distance is recorded as information. Owner to confirm.
- R16 (task 2, agents): `exp2`/`ln` are std (glibc, bit-equal to NumPy here; the libm crate is not); their wasm
  results are not yet checked (A5 wasm). pandas' "high" CSV float parsing is not replicated (we round correctly).
  Extra warnings where Python is silent: target_without_edge, replicates_averaged, time_snapped, tf_mrna_fallback,
  tf_sites_only, row_not_fitted, declared_drive, drive_not_used, own_site_edge, kinase_without_data,
  conditional_site, site_dropped, edge_not_fitted, scaled, series_without_baseline, time_not_used.
- R17 (network exports): signs come from the fit, not the network: component → activity carries sign(β)
  (`unknown` when β = 0), activity → target is positive (α ≥ 0); the network sign (not used by the fit) goes only
  in the SBML annotation. qual is written as TabularQual CSVs, not XML; CaSQ and ySBGN are GPL and not used.
- R18 (task 6, KinOpt KKT sheets): the KKT and KKT Multipliers sheets are computed in KinOpt's own layout (every
  β, one sum per kinase, baseline α and constant series with `baseline_share`). The β = 1 we fix get ∂F/∂β from
  `Objective::fixed_grad`; the λ of their sums, which our solver does not carry, is −∂F/∂β (exact stationarity).
- R19 (task 6, KinOpt study runs): KinOpt writes the tables made from a study to `<results>/study/{input1,ids}.csv`
  and records them as the run's inputs. ptmweight writes no such intermediates: `config.input1`/`ids` are null and
  `inputs` lists the study's own files (`study_<file>`, sha256 from the study record) and the network files. Cost if
  wrong: a reader that re-opens `config.input1` of a study run finds nothing.
- R20 (task 6, KinOpt bundle): KinOpt's `add_ids` reads the null protein of multistart_parameters' β rows as NaN
  and `NaN or own` keeps it, so those rows have no `site_id`; ptmweight writes the same null (rule 4). The
  bundle's `kinase_series` is the fitted components of each kinase, time by time (KinOpt melts all of the
  kinase's rows of fitted_series.csv: the same rows). No `logs/` (listed in `missing`); every input Warning and
  export id change is in `manifest.warnings` (rule 10). `producer.repository` is ptmweight's; no `doi`.
- R21 (task 6, TFOpt runs): TFOpt writes the model tables it reads to `<results>/inputs/{input1,input3,input4}.csv`
  and lists them in `run_config.inputs`; ptmweight writes no such intermediates (as R19): `inputs` lists the files
  the user gave (`data_source`, `input1_source`, ..., `ids`), the bundle copies those (`source_inputs`) and its
  `inputs` is empty. The bundle's tf_activity, contributions, reconstruction and resim tf_series are computed from
  the series in memory (TFOpt re-reads input1/input3), with TFOpt's source labels. Cost if wrong: a reader that
  re-opens `inputs/input1.csv` of a run finds nothing.
- R22 (task 6, TFOpt KKT and per-start values): the KKT sheets are computed in TFOpt's padded vector (padding
  fixed at 0 with gradient 0, the single-series and constant-series beta from `fixed_grad`) with TFOpt's estimated
  lambda; `final_error`/`projected_gradient_inf` are max|x - P(x - grad)| in our layout (the fixed entries project
  onto themselves exactly; TFOpt's bisection may leave ~1e-16 there). Dual feasibility is written -0.0 when it is 0,
  as TFOpt's `max(-min(mu), ..., 0.0)` gives. The run message is `_Engine.run`'s, built from SciPy's text. Metadata
  `tool` stays `TFOpt` (the preset); `version` and `tfopt_version` are `ptmweight <ver>` (spec section 5).
- R23 (task 6, TFOpt bundle): `parameter_order_sha256` hashes TFOpt's own labels, where pandas' `map(_site)`
  turns a TF-level row's None into NaN, written `beta <TF> nan` (the KKT labels say `TF`); ptmweight writes the
  same text, so the hash equals the reference's (rule 4). The bundle's run_config/config record shareable paths
  (`_shared_paths`, `os.path.abspath` against the working folder). As R20: no `logs/`, Warnings in the manifest,
  ptmweight's repository, no `doi`.
- R24 (task 7b, TFOpt analyses): the 12 analysis tables are computed from the series in memory (as R21), in
  `analysis::tfopt`, with `analyze`'s defaults (bound_tol 1e-6, 3 early and 3 late points, no renormalisation).
  Ties in pandas' `sort_values` (regulatory_load by total load, curve_similarity by rank) keep the input order
  (pandas' quicksort is not stable past 16 rows; a tie needs equal floats). The "no fitted beta" warnings follow
  the Alpha order (TFOpt iterates a `set`). Value check (`gates/analysis_tfopt.py`): TFOpt's own `analyze`,
  `_network_tables` and `curve_similarity` on ptmweight's workbook, with the model's series patched in for
  `workbook_signals` (no inputs/input1.csv, R21). Cost if wrong: tie order of equal loads or distances.
- R25 (task 7a, ties): in one-key sorts (pandas `sort_values`, default quicksort) tied rows keep their input
  order. NumPy's quicksort argsort is unstable and on x86 uses x86-simd-sort, so KinOpt's order of tied rows
  depends on the CPU; the value check takes its verdict with pandas' `nargsort` forced to kind="stable" and
  reports KinOpt unchanged separately (Pinto2023: `knockout_matrix` row order of 20 tied targets differs, values
  equal). Cost: tie order of knockout_matrix, labelled, top_kinase_site versus a given KinOpt run.
- R26 (task 7a, knockouts): `weights @ acts` is summed in order without FMA (rule 8) where NumPy calls OpenBLAS
  dgemv. Cost: last-bit differences for sites with several kinases (none seen in the 4 cases).
- R27 (task 7a, series): the analyses use each Beta Values row's fitted series from the layer (KinOpt reads
  fitted_series.csv, which ptmweight does not write: R19/R20); the check reads them from resim/kinase_series.
  Cost: with duplicate (GeneID, Psite) rows in input1 KinOpt's lookup takes the last one (not checked).
- R28 (task 7a, float operations): sums follow pandas and NumPy (pairwise `np.sum` from -0.0; groupby sums by
  `np.add.reduceat` when sorted without NaN, else the Kahan kernel; NumPy's linear quantile with its lerp branch).
  Cost if a later pandas or NumPy changes these paths: last-bit differences.
- R29 (task 8, plot scope; owner's decision 2026-12-28): ptmweight draws every static matplotlib chart of KinOpt
  and TFOpt (charton SVG, PDF by svg2pdf, PNG by resvg with `--png`, the embedded Inter subset). Not drawn: KinOpt's
  t-SNE plots (scikit-learn's stochastic t-SNE), TFOpt's PCA.png (2-component PCA and clustering), the Plotly
  HTML files (`sankey.html`, the per-target `model_fit` HTML) and both `report.html`. Charts are redrawn in
  ptmweight's style (Okabe-Ito, viridis), not pixel copies of matplotlib; file names are the tools' with each
  format's extension. svg2pdf writes resource dictionaries in HashMap order: `plots::canonical_pdf` sorts those
  one-line entries in place (same byte offsets), so the files are a function of the data.
- R68-R81 (smooth agent, branch smooth-2d-front, merged 24f1514; provisional rulings it made): R68 an ε-active entry
  steps onto its bound or kink, and in a block whose entries are all active the one with the largest move stays free
  (else d = 0 and pg stays stuck); R69 the Newton preconditioner's diagonal is floored at 1e-10; R70 the front
  distance is the max-norm of (Δu, Δv_α, Δv_β); R71 1-D points are ordered along λ̂; R72 the 2-D front is built from
  chains plus a grid; R73 the rule for which pairs stay open for fills; R74 the softplus difference switch (S3); R75
  the power-iteration parameters of C_fit; R76 the λ̂ range must satisfy 0 < lo < 1 < hi; R77 fills run the warm
  start plus `weight_time_starts` perturbed starts, chosen by converged and KKT, then F_fit, then start id (cost:
  about +55% fill time; replaces "fills keep a single start"); R78 the Taylor reference of the ΔΦ test; R79 the
  Gauss-Newton diagonal uses the square-loss weight for every ρ (a weaker preconditioner if wrong, never a wrong
  answer); R80 R66's neighbours are along chains plus grid neighbours, only the free end checked against every point;
  R81 Newton runs only on Φ solves that end at SPG's iteration limit. R84 perturbed starts are keyed by the point's
  place on the front (λ̂), not insertion order; R85 starts within 1e-8 relative of the lowest Φ (fills: F_fit) are one
  minimum, the lowest id chosen. Recorded, no rule changed: A9 margins are thin (residual up to 1.000 of its bound,
  β rel_err up to 8.9e-5 against 1e-4); about 700 of 2498 tfopt 2-D fixture points have curvature the Newton solve
  cannot certify (not diagnosed).
- R93-R97 (task 9d, 9f): R93 cross-validation folds: the static objective rebuilt on the layer without the left-out
  interior time (normaliser and penalties from the kept data), τ the full design's without τₘ (S5's t₁ fixed), the
  fold's own scales from the full static θ, each point refitted at its λ̂ by one Φ solve warm-started from the fold's
  own static solution (one SLSQP start), so no refit starts from a Θ fitted to the left-out time (the first version
  warm-started from the point's Θ; A8 chose the same point either way). Cost if wrong: one start per refit can land
  in another basin on non-convex fronts. R94 the CV score at tₘ is the full problem's data term there,
  inv_c·wₘ·Σ ρ(y − ŷ); ties go to the first point in front order (λ = ∞ first). R95 knee: argmax (1 − F_var/F_var,free
  − u) over the KKT-passed points (Kneedle's difference curve on S2's coordinates; also defines the 2-D knee). R96 the
  band at λ = ∞ is over the static solve's accepted starts within BAND_REL in F. R97 the A8 layer's free choices
  (spec leaves them open), fixed before A8 ran: all 6 regulators per target (72 edges, so the 12 switching edges can
  fit in the top quartile at all), one series per regulator, X_j = 1 + 0.6 sin(ω_j τ + φ_j), the switching edge 0.05
  → 0.55 over three steps, the rest scaled to stay on the simplex, seed 1.
- R102 (task 11): A11 has no pass rule, so its status is `measured`, not pass. Both sides run with defaults on
  a fresh copy of the study (plots and bundle included); 3 static runs per side (medians), 1 smooth run
  (ptmweight only). The Criterion benches run on the invented synthetic layer, not on a reference study (no data
  in benches). CI runs the full workspace tests, so it shows the failing A8 and A14 tests instead of skipping
  them (rule 5). The smooth-mode fixes the owner approved are filed as issue #1, to be done after task 11.
- R104 (A8 layer, owner's decision 2026-12-29, option 1; written before any new design was tried): the R97 layer
  cannot give α back (no point of its front is within 0.05; static RMSE 0.15), so A8 is rerun on a layer that meets
  a recoverability rule fixed here. ACCEPTANCE's terms stay: 12 targets, 6 regulators, 10 times, one switching edge
  per target with a piecewise-linear α(t), σ = 0.01 of the range, RMSE ≤ 0.05, top quartile, static > smooth. The
  rule, checked on every candidate before the noisy run: (a) per target, the T × (n−1) simplex-reduced design
  (columns X_j − X_n of its n regulators' series) has 2-norm condition number ≤ 10; (b) on the noiseless layer
  (σ = 0) with each preset's defaults, the best point of the front has α RMSE ≤ 0.01 (a fifth of the tolerance).
  Designs are compared on (a) and (b) only; the noisy run (seed 1) is made once, on the first design meeting both,
  and its result stands. The R97 layer stays in `synthetic` for the record, with its (a) and (b) results; its A8
  fail (e512276) stays reported. Cost if wrong: a layer easier than real data; (a) and (b) are what make the gate
  test the estimator and not the layer.
- R121 (2027-01-02, subagent builds, reviewed by the coordinator): validate/entities/ids-input: a Python traceback
  becomes `error: ...` with the same exit code; `validate` takes the path and `--condition` only (no override flags);
  it prints no run-manifest warnings (Python's has none); `ids-input STUDY` ignores `--input1/3/4` as TFOpt does;
  unreadable files worded as Python's OSError (`vfs::py_os_error`, also in `run`). TFOpt readout figures: dominance
  bins fixed at 0-1; activating/suppressing keeps `head(top_n)` of the load-sorted table; network edge width by
  |effect|; networks draw every edge; a scatter label with no free place is left out. Cost if wrong: small, each a
  local change.
- R123 (2027-01-02, subagent build, reviewed): smooth selected-point figures: KinOpt reads `[plots]` too (config.toml
  and a study's kinopt.toml, refused before); "fit error" in the fit figures is the MSE over times whatever loss_type;
  β with `vary = alpha` gives "no variation"; single-component regulators (β = 1, not fitted) are left out of smooth_beta_t;
  "no variation" means no series changes over time; pages over 12000 units are scaled down. Cost if wrong: local changes.
- R122 (2027-01-02): KinOpt study record `files_sha256` was sorted (BTreeMap); now in KinOpt's order (config, data,
  bundle files, mechanism, ids, settings), and so `inputs` of study runs (R19). Found by rerunning A0 kinopt.
- R120 (2027-01-02, owner's list item 3): ptmcurve bundles as a TFOpt study layer's source
  (`[[observables]] bundle`), TFOpt 0.4.0's `_bundle_rows`, `_bundle_ids` and `_reference_time` line by line
  (`inputs/tfopt/study/bundle.rs`). The CSVs are read as text: `used` is true/1/yes after strip and lower-case, as
  pandas' bool and int inference turns the usual spellings into them (an all-numeric `used` column of `01` would be
  1 to pandas and not used here); `time` and `value` parse as Python floats, a cell that is not one dropped as
  `to_numeric(errors="coerce")` drops it. A format-3 protein layer without a `protein` column is refused with a
  message (TFOpt raises a KeyError). A bundle's rows are read where TFOpt reads them (after the id table and the
  meta sheet), so the first of two errors is TFOpt's. Gate A0 part 4 (`gates/a0_tfopt.py`): 6 invented studies and
  14 refused ones built from the example study; arrays, study records and every error text equal TFOpt's. One
  difference, not changed: TFOpt's `assemble` takes genes `{acc: g ... if g}` from a DataFrame that holds a missing
  gene as NaN, and NaN is truthy, so a later row without a gene (every bundle row has none; a sheet's site row with
  an empty gene cell) overwrites the accession's symbol with NaN (Entities gene empty, tf_data gene NaN).
  ptmweight keeps the symbol. With that one line of TFOpt changed to skip NaN, all 151 A0 checks pass (scratch
  run). A0 tfopt is `fail` on it (11 checks) until the owner decides (Open questions). Cost if wrong: none on the
  fit; the gene column of the Entities sheet and tf_gene in Alpha / Beta Values.
- R119 (2027-01-02, the deferred minor of R110): an L1 round that stops on the fused Newton test, the budget or
  L1_STILL_ROUNDS takes SPG's verdict at x; a Newton pass that SPG's test does not confirm (the inexact prox's warm
  start differs between the two tests) no longer ends the solve as MaxIter before its budget: it goes on
  (`shift::l1_round_end`, unit test `a_newton_pass_that_spg_does_not_confirm_goes_on_while_budget_is_left`, failing
  before the change). A solve whose tests agree returns as before, bit for bit. Cost if wrong: more iterations on
  such a point, at most the budget.
- R118 (2027-01-02): A14's selected-point part (amendment 7) is built: each run's selected point is the run path's
  (`smooth::select::select` with `weight_time_select`, default cv, as `fit_smooth` calls it), and its Θ (α(t),
  β(t) in the smooth layout) is compared elementwise within 1e-6 absolute; a case passes only with it. The result
  file records both runs' rule, index, λ̂, CV refits not passing KKT and max |Δα, β|. Cost if wrong: none on the run
  path; the gate's verdict.
- R117 (owner 2027-01-01: "trust region step first"; measured, not adopted): the fused Newton step with Steihaug-Toint
  CG in ‖z‖ ≤ Δ (negative curvature to the boundary), the step accepted at ρ = actual/predicted ≥ 0.1, Δ quartered
  below 0.25 and doubled above 0.75 on the boundary, R111's acceptance kept. On the replayed loss-0 start (R115) the
  model holds only to Δ ≈ 0.016: at Δ = 1 it predicts a decrease of 1.5e-8 where Φ rises 5e-4, and the accepted
  steps lower Φ by about 3e-10, later far less. 30 000 iterations each (AMD EPYC 7451, loaded): the call ended at
  pg halving as now, pg 5.2e-9, Φ 2.073529228e-1; without that end (up to NF_MAXITER per call) 16 839 Newton
  iterations, pg 1.5e-8, Φ 2.073529216e-1; Δ also kept between calls, 21 450, pg 2.7e-9, Φ 2.073529356e-1. SPG with
  the current step: pg 8.0e-10, Φ 2.073529163e-1. None reaches the tolerance; the current step stays. The valley
  is curved at a scale far below the step sizes that would cross it in few steps, so a second-order step alone
  does not help. What next is the owner's call.
- R116 (owner 2027-01-01: "exact Hessian-vector product"): ∇²F_fit·v is exact (`SmoothObjective::hess_fit_vec`,
  forward over reverse through the layer; ρ″ and g″ in closed form; the penalties' affine gradient as G(v) − G(0)),
  replacing the central difference (and PN_HV_STEP) in every Newton step and in A9/A14's sensitivity. Test
  `tests/hess.rs` (12 settings): symmetry 1e-17 to 1.5e-16 (the difference: 1.1e-12), the difference within 1e-10
  relative. One H·v is one gradient evaluation instead of two. It does not end the loss-0 crawl (R115): the replayed
  start still reaches SPG_MAXITER (30 000 iterations: pg 8.0e-10 against 1.1e-10), CG still meets curvature of −1e-9
  to −1.5e-4 of the largest, now exactly: Φ on the identified structure is not convex there, not noise. A step
  along the direction of negative curvature (at 1 and 0.1 times the truncated step) was measured and dropped (pg
  7.7e-10, 3.2e-8). Test `newton_reaches_the_dense_kkt_solution_where_spg_stalls`: its active set is now the
  entries within ε_mach·max(1, ‖x‖∞) of a bound (R91's convention), not equal to it: one entry ends at 2.3e-17 with
  the exact product, and the exact test took it as free. Suite: 209 passed, the long gates skipped; their results
  predate R116 and are rerun with it. `a8_recoverability.json` regenerated by its test (max errors 2.11e-6,
  1.68e-7, from 2.12e-6, 2.21e-7).
- R115 (investigated 2027-01-01, probes not committed). (a) Refined A14-L1's 18 over-tolerance points (TFOpt 2-D
  time ×3, the fronts rebuilt in a probe: base 1 068 s, ×3 1 356 s; AMD EPYC 7451): 17 reach the same Φ in both runs to 1e-11 to
  1e-16 relative with θ 1e-5 to 8e-4 apart, none with certified curvature, so amendment 8 allows no more than 1e-6
  (their Δv 1e-6 to 3e-5): flat minima, the minimizer not unique. One (λ̂ (0.0087, 0.0045)) is a second minimum,
  run 2's Φ 1.25e-6 higher (beyond SELECT_REL), another start selected. Not solver failures; the rule at such
  points is the owner's (rule 5: no change). (b) The loss-0 TFOpt 2-D front: a start at λ (7.05e-9, 1.23e-2),
  replayed, keeps lowering Φ (2.0735296e-1 at 300 iterations, 2.07352916e-1 at 30 000) with pg 7e-10 against
  1.1e-10, and hits SPG_MAXITER (about 10 min). Every fused Newton call's CG meets curvature of −1e-10 to −1e-7
  against a largest 8e-2, the finite-difference H·v's noise: the reduced Hessian is singular to that noise; the
  steps (|d| up to 31) are accepted at 2⁻⁷ to 2⁻¹⁰ and pg rises 10-100×. Stopping CG at curvature below 1e-9,
  1e-7 or 1e-5 of the largest: still MaxIter at 20 000 (pg 4.0e-9, 8.9e-9, 1.2e-9; unstopped 2.0e-8), not
  adopted. A probe of the whole front (first 376 starts): 9 at SPG_MAXITER.
- R114 (A14-L1's TFOpt 1-D data ×10 fail, investigated 2026-12-31): not static-solve accuracy, as in L2 (Δu 1.5e-6),
  but two local minima of Φ_λ, as in R107 (3). Both paths solve λ̂ = 0.96033 exactly; run 1 lands at u = 0.9725,
  run 2 (data ×10) at u = 0.768, Φ 2.3% lower. The jump makes run 2's path bisect there, so from that point the
  two point lists pair different λ̂ (121 points over tolerance). At the four λ̂ both runs hold, Φ differs by 1.8-4.3%,
  three times lower in run 2 and once in run 1: the standard path keeps whichever branch its warm start finds. The
  same variant under `weight_time_numerics = "refined"` (which keeps the lower minimum, R107) passes: 0 points
  over tolerance, |Δu| 1.4e-8, |Δv| 2.4e-8 (probe, not a gate run). Ruling: recorded, no change; standard stays as
  R108 decided (default, A14 standard fail). Refined A14-L1 not yet run as a gate (its two TFOpt 2-D loss-0 fronts
  took 3 h 41 min in the standard run). Cost if wrong: standard L1 fronts can report a point 2-4% above the lower
  minimum at the same λ.
- 2026-12-31 19:35 CET, owner: refined A14-L1 and A8-L1 stopped. Refined A14-L1 was at 11 of 12 variants (the
  tfopt 2-D data ×10, loss 0 variant unfinished): 10 pass, tfopt 2-D time ×3 has 18 of 2498 points over tolerance
  (|Δv| 1.9e-3, not investigated). A8-L1 had run 8 h 38 min without printing. Both `not run` in GATES; to finish,
  rerun their commands (GATES), and look at the 18 points first. The tfopt 2-D loss-0 fronts (about 1 h 50 min
  each) are the slow part of both and have not been profiled (R111-R113 profiled the default loss).
- R111 (L1 endgame, owner 2026-12-31: "all three", options 1 → 2 → 3, the prox solver replaced included): the
  A9-L1 fails and the 5 h 53 min TFOpt 2-D front had one cause, starts that reach their minimum and cannot
  certify it. Profiled (callgrind, timing probe; AMD EPYC 7451): 99% of a solve is the prox. Replayed start
  (λ̂ (0.001, 1.0), start 4, captured from the front): pg 3.8e-10 against 1.1e-10 after 270 iterations, then
  100 000. SPG's predicted decrease δ = g·p + h(x+p) − h(x) came out +1e-14 at its capped step σ = 2.1e4 (its two
  terms ±7.3e-10 cancel below the prox's rounding at that step: the prox's tolerance, 10⁷ Chambolle-Pock
  iterations and a cold start all give the same pg); the Newton step's Armijo test rejected a full step that takes
  pg to 1.8e-12 with Φ higher by 3e-12 relative (CG also meets negative curvature, −7e-6, there). Ruled out by
  measurement: prox accuracy, an LM shift in CG, a negative-curvature step, shrinking σ. Ruling: the full Newton
  step is also accepted when it at least halves pg and raises Φ by at most SELECT_REL·|Φ| (R85's resolution of one
  minimum; no tolerance changed, the verdict stays SPG's test). That start converges in 13 s; its Φ is that of the
  run that stalled to 5e-13 relative, 3% below the start the gate run selected there. Commit fa0f6bb. Cost if
  wrong: a point reached by an uphill step of at most 1e-8·|Φ|, inside what the front treats as one minimum.
- R112 (L1 no-move stop): a start (λ (7.05e-3, 8.0e-3), start 3) sat at pg 9.447e-11 against 9.444e-11 where no
  round moved x by a bit. Ruling: an L1 solve ends after L1_STILL_ROUNDS = 10 rounds in a row that leave x the
  same to the bit, with SPG's verdict (a failed line search; the start does not pass). Only a fixed point is
  stopped: a looser "little progress" stop was not made, since starts in the gate run converged after 20 000+
  iterations. Commit 200343a. Cost if wrong: none for the verdict (later rounds repeat); a start the prox's warm
  state would have moved after 10 still rounds.
- R113 (the L1 prox by groups): no block or variation row ties one group of entries to another, so `Domain::prox`
  solves each alone: blocks off the rows or of one weight by the projection; two rows whose blocks are {p_m, q_m}
  (c = 0) exactly (y_q = 1 − y_p: a weighted 1-D variation, `tv1d`, Johnson's dynamic program, weights capped at
  2nR, then the box); the rest by Chambolle-Pock on their rows alone. Tested by tv1d's optimality conditions and
  against the joint prox run to 1e-13 (worst 1.0e-13 relative). Five TFOpt 2-D points: 54.2 s → 20.3 s. Commit
  bdbe1d1. Deferred minor: a solve whose Newton test passes where SPG's verdict at that x does not returns MaxIter
  before its budget (seen once, pg 1e-5 relative above the tolerance, in the R112 run; not reproduced after R113).
- R110 (L1 speed, owner's decisions 2026-12-30 in a question round: the fused-group Newton step; gates rerun once
  after it): SPG alone crawled near the L1 solution. A point took up to 38 000 iterations, and the TFOpt 2-D front
  did not finish in hours, because a first-order method is slow on the nonsmooth variation. `smooth::fused`
  identifies fixed entries, fused pairs and block sums, then takes a Newton step on the smooth problem they leave
  (docs/l1-variation.md, phase 3). `solve_l1` alternates SPG runs of L1_SPG_CHUNK = 20 iterations with Newton calls
  of ≤ 50 iterations. A call ends when an iteration fails to halve pg. The verdict is always SPG's KKT test.
  Measured (AMD EPYC 7451): KinOpt 2-D, 60 points, 127 s → 1.8 s; TFOpt 1-D 89 s → 12.4 s; same points, 0 KKT
  fails. Rejected after measuring: a prox accuracy following pg and a self-tuning step bound. They added KKT fails
  (up to 44 points) and saved little. Cost if wrong: a Newton point on a wrong structure. The Armijo arc on Φ and
  SPG's final test keep it from being reported as converged.
- R109 (L1 solve stall, f4c778e): a point whose pg sat at the inexact prox's noise (≈4e-10 against 2e-10) failed
  SPG's first line search. The shift step returned the same θ, and the pair repeated to max_iter: 10⁵ iterations,
  2 191 s in the regression test, and A14-L1 stuck for hours. `smooth_solve` now stops when neither run moves θ, on
  SPG's verdict. Same θ and status; only iterations and time change. Cost if wrong: none to the results.
- R108 (owner's decisions 2026-12-30): refined numerics (R107) stays opt-in, default `standard`; the default gate
  A14 stays fail, refined A14 pass. Fix 5 (L1 variation) is to be built exactly, with a primal-dual method for the
  proximal step, not by smoothing; spec and ACCEPTANCE amendment first, for the owner.
- R107 (issue #1 fix 4 and the tighter static solve, owner's go-ahead 2026-12-29 "under a different mode", to be
  confirmed with the owner): `weight_time_numerics = "standard" | "refined"` (spec §6 S7), default standard, whose
  path is unchanged (A14 rerun, every case identical to the committed result). What A14's four failures were, and
  what refined does about each:
  (1) TFOpt data ×10: SLSQP stops on F, so θ_static of the two runs differ by 1.9e-6 (default loss) and 4.4e-6
  (loss 0). Refined polishes θ_static by SPG on the common shift at λ = 0 to pg ≤ 1e-14·‖∇F‖∞ (`refine_static`):
  4.5e-12 and 6.2e-14 apart (test `the_refined_static_solutions_of_the_tfopt_variants_agree`, failing when the
  polish returns its start). The static tables keep SLSQP's θ.
  (2) Time ×3 cannot be made bit-identical: TFOpt's PCHIP (slopes dy/h) puts the TF series 1 ulp apart when t is
  scaled by 3 (3h is exact, dy/(3h) is not (dy/h)/3), and that arithmetic is TFOpt's (rule 4). Refined does not
  need it.
  (3) Two minima: the TFOpt fixture's 1-D front has two branches of Φ_λ that coexist near λ̂ 10-15 (u 0.90 and
  0.79). A solve warm-started from one side stays on its branch, so where the path jumps depends on how it got
  there (base run λ̂ 10.006, time ×3 run 10.18): the 1-D time ×3 failure, and in 2-D the split decisions, hence
  different point sets. On that stretch the standard front reports points that are not the lower minimum at their λ
  (up to 1.3 % in Φ). Refined warm-starts each new point also from the points around it, and exchanges warm starts
  between neighbours (re-solve from each neighbour's Θ, keep a Φ lower by more than SELECT_REL, again over the
  neighbours of what changed); in 1-D then refines again, in 2-D after each batch of corners, before the next
  split. Test `refined_path_points_hold_the_lower_minimum` (5 points fail with one-sided warm starts, 2 with a
  post-build exchange in fixed rounds, 0 now). An exchange only after the 2-D build was measured and is not enough
  (2-D time ×3: 580 points over tolerance, different point sets).
  (4) Small curvature: with (3), 2-D time ×3 had the same 2500 points but 37 over tolerance (Δv_β up to 6.9e-6,
  all at λ̂_β 2e-5-2e-4, curvature uncertified in both runs, Θ 1e-4 apart). These minima are isolated: solved
  further, both runs' copies meet (Θ 1e-12 apart by SPG after 2e5 iterations, by projected Newton in 13-87
  iterations, 0.02-0.12 s a point). Refined ends with that Newton pass over every point, kept when pg falls and Φ
  does not rise beyond 1e-14 relative.
  Fix 4 as written in the issue is not what A14 needed: its second half (pseudo-arclength steps) is not
  implemented (rule 12: the distance rule already places points by the front's geometry); its first half
  (bisection before ε-fills) is not implemented either: none of A14's failures came from a fill, and A9 passes on
  the fixtures and Pinto2023 with the augmented-Lagrangian fills. Owner's decision 2026-12-30: both halves closed
  as not needed (L2 keeps its AL fills; the L1 front bisects only, R108); issue #1 gets a summary comment once
  fix 5 is merged and is left open for the owner. Cost, measured on erekose (AMD EPYC 7451): the 2-D
  TFOpt front 696 s for the base and time ×3 pair against 191 s standard; 1-D within seconds. Refined A7, A9:
  pass, every finite point `kkt` (`gates/results/a7_smooth_refined.json`, `a9_smooth_kkt_refined.json`). Refined
  A14: pass, 12 of 12 variants and (iv), max |Δλ̂| 0, |Δu| 4.5e-10, |Δv| 7.5e-9, 33 min
  (`gates/results/a14_scale_free_refined.json`). The default gate A14 stays fail.
- R106 (issue #1, owner's go-ahead 2026-12-29, "under a different mode", to be confirmed with the owner once it
  works): fix 3 done (ACCEPTANCE amendment 9, `KktStatus` with the 4-ulp probe; A9 and A14 read it, the solver's
  decisions keep `kkt_passed`, so a run's results are unchanged). The issue's diagnostic, then, before fix 1: at the
  5 points nearest their bound in each fixture case and on Pinto2023 (tfopt defaults), pg with ∇F_α, ∇F_β in
  double-double equals pg in double to 4 digits at every point; 0-10 of 25-104 differences are inexact (two doubles
  within a factor 2 subtract exactly, Sterbenz); the near-1 ratios are SPG stopping at its tolerance; PG_FLOOR is
  10⁵-10⁹ below pg on Pinto2023. Fix 2's λ* (5.2e13 on Pinto2023) is 14 orders above the largest λ on the front
  (1.7). Since S1/S2 (the scale-free λ range) neither fix has a point to act on, so neither is implemented (rule 12),
  pending the owner. A9 after fix 3: pass, all 5571 fixture points `kkt`. A14 after fix 3: unchanged, 8 of 12; its
  four failures are not precision-floor effects (tfopt 1-D time ×3: uncertified curvature at 2 points, tolerance
  1e-6, Δv 3.0e-6; 1-D data ×10: θ_static differs by 4.4e-6, which amendment 8 excludes; 2-D time ×3: different
  local minima; 2-D data ×10: 2497 vs 2500 points at the cap). Results `gates/results/issue1_diagnostic.json`,
  `a9_smooth_kkt.json`, `a14_scale_free.json` (run on erekose, AMD EPYC 7451; earlier runs on the Xeon).
- R105 (A8 layer under R104; committed before the noisy run): R104's (b) shows why R97 and other layers fail. At
  the front's free end the estimate is the exact fit with the smallest F_α, so α comes back only if the truth passes
  that problem's KKT test: F_α's gradient at every time must lie in span{X(tₘ), 1}. Two consequences fixed the
  design: (1) a target's non-switching regulators must agree at the times where its ramp bends (with the switch's
  change shared equally among them); (2) F_α = Σ (Δα/Δτ)² is flat for steps ∝ Δτ², so the ramp's steps are spaced
  so (`Ramp::Penalty`), not equally per time index as in R97. It stays piecewise linear, in the coordinate the
  penalty measures rather than in t; R97's ramp was linear in the index, not in t, either. Candidates tried, on
  (a) and (b) only (KinOpt preset, noiseless): R97 (a 7.4, b 0.123); 4 edges per target on R97's series, ramp 3 or 6
  steps (b 0.106, 0.091); 4 edges on six distinct shapes (a 13.3, b 0.136, 0.119); regulators split into switching
  {0, 1} and others {2-5} that agree at the bend times, index ramps (a 29.4, b 0.048); three more choices of the
  others' shapes (a 23.0, 20.2, 9.2); the last with the penalty ramp passes (a 9.2, b 2e-6 KinOpt, 2e-7 TFOpt) and
  is `synthetic::design` (results `gates/results/a8_recoverability.json`). 48 edges, so the top quartile is the 12
  switching edges exactly. The benches stay on the R97 layer (`synthetic::r97`), so docs/BENCHMARKS.md still
  describes what ran. Cost if wrong: the layer is built so that the truth is the penalty's own choice; A8 then tests
  noise and CV selection, not whether real α(t) is the smoothest explanation of real data (it need not be).
- R103 (smooth figures; owner's decision 2026-12-29): R29 left out KinOpt's t-SNE and TFOpt's PCA as static
  figures; in smooth mode a weight is a curve, so the owner chose four embedding figures, each by PCA, t-SNE and
  UMAP, with the raso crates (spec §6 "Figures"). The crates are built without their rayon feature and seeded
  with 0, so a figure depends on neither the thread count nor the run (test `embeddings_depend_only_on_data_and_
  seed`; `a_smooth_run_draws_its_embeddings_the_same_twice` compares the bytes of two runs). The per-target α path
  is PCA only: with T ≈ 10 points t-SNE and UMAP have no neighbourhoods to preserve. Data that do not vary give a
  "no variation" figure rather than an embedding of rounding noise (threshold 1e-9 relative): on the TFOpt
  fixture, fitted α is constant in time, so the edge trajectories and α paths say so. Labels avoid Θ, ★ and ■,
  which the embedded Inter subset lacks.
- R98-R101 (task 9e, contract 1.3 in the run path): R98 a smooth run (`weight_time_mode = "smooth"`) builds the
  front and selects its point in `KinoptRun` / `TfoptRun` right after the static solve (stage `front`), so the CLI,
  the wheel and the wasm job all get it; `setup_*` refuses a smooth run whose objective cannot be built (T < 4)
  before any solve. Cost if wrong: the front's time lands in the solve call, not a separate one. R99 the 1.2 tables
  keep the static solution; the 1.3 tables use the reported layout (the Python tool's rows, `reported(fit, θ(t))`
  per time), and the bands and edge variation are computed on reported values, so a band is the min/max over
  R96's accepted starts of what the tables show. R100 the workbook's smooth sheets (Alpha(t), Beta(t), Pareto Front,
  Edge Variation) follow the Python tool's sheets, with the Python sheets' column names (Gene/Psite/Kinase,
  mRNA/TF, Status); the network keeps the static α in the model and α(t) (β(t) with alpha_beta) in the ptm
  annotation. R101 no smooth plots (the spec lists none; rule 12). The wheel's `.front` is the Pareto Front sheet
  as a dict of NumPy columns. Not done: wasm jobs per front point or CV fold (the front runs inside `finish`).
- R89-R92 (owner decisions, 2026-12-29, on the report at f566224, where R87 removed every KKT failure and A9 failed
  only on R86's residual bound): R89 the orthant step is the exact projection onto box ∩ sum ∩ orthant, with a
  re-solve when a kink entry's step leaves its orthant (the literal "zero then project" stalled at pg 8.8e-7). R90
  the multipliers minimise the ∞-norm of the residual (Chebyshev), matching the bound's norm (least squares failed
  116 points at 1.0-1.3× the bound with μ = λ to 3e-9). R91 an L1 entry is at the kink when |β| ≤ ε_mach·max(1, ‖θ‖∞)
  (exact zero counted rounding-level entries as free: all 82 fixture μ failures). R92 merge the smooth branch with A14
  marked fail and its test left failing, not ignored; the open causes are recorded (static θ under data ×10, basin
  switches and cap counts on the non-convex TFOpt 2-D front, uncertified curvature). Cost if wrong: R92 leaves a red
  test on develop until A14 is resolved.
- R82-R83 (owner decisions, 2026-12-29, on the smooth agent's report at 92fb896): R82 diagnose the A9 β multiplier
  failures first, no rule changed (outcome: the points are right, SLSQP's multipliers are off; a 1e-14 polish
  accuracy did not change them). R83 make the scaled fronts themselves match, A14 unchanged (outcome: R84, R85 applied;
  the rest needs a spec change: static θ differs by 4.4e-6 under data ×10, flat directions at small λ̂, basin switches
  on the non-convex 2-D front).
- R86-R88 (owner decisions, 2026-12-29, on the report at d1f2124): R86 A9 multipliers from the point by least squares,
  SLSQP only confirms it (spec §6 S2, ACCEPTANCE amendment 8). R87 orthant projection (OWL-QN) in the Newton arc at
  the L1 kink (spec §6), for the KKT failures at λ̂ ratios 1e6-1e7 where the Newton direction was not a descent
  direction. R88 A14's u, v tolerance tied to each point's stopping accuracy (amendment 8; rule fixed before it is
  rerun). Cost if wrong: R86 trusts the point's own stationarity over an independent solver's multipliers (SLSQP
  still confirms optimality); R88 is a looser A14 where the front is flat, and does not by itself make 2-D point
  sets at the cap match.
- R64-R67 (owner decisions, 2026-12-29, on the smooth agent's report of branch smooth-2d-front b78de67, where A9
  failed at iteration-limited points, A14 failed on 5 of 12 variants and the point caps bound on every front):
  R64 keep `weight_time_front_tol` = 0.02, caps raised to 128 (1-D) and 2500 (2-D). R65 a two-metric projected
  Newton refinement where SPG reaches its iteration limit (spec §6), not a narrower λ̂ range. R66 dominated points and
  ends are re-solved from the better neighbour (Pinto2023 tfopt 2-D: the free corner was a poorer local minimum,
  F 31.086 against a neighbour's 30.991, giving u < 0 at 89 points). R67 ACCEPTANCE amendment 7: A14 compares u, v at
  points passing A9 in both runs and α(t), β(t) at the selected point only. Cost if wrong: R64 makes a Pinto-size
  2-D front take far longer (measured 4 min 51 s for 255 points, so roughly 10× for 2500); R65 is new solver code.
- R56-R63 (task 10c, wasm front end, merged ffe09df): R56 every input read and result write goes through `vfs`
  (std::fs natively, an in-memory tree inside `with_memory`), so there is one set of writers; all front ends write
  through `KinoptRun::write` / `TfoptRun::write`, the wasm job using setup + select where the CLI and wheel use
  setup + solve. R57 workbooks are read from bytes with calamine (format by extension). R58 in memory the files live
  under `/ptmweight`, the config at `/ptmweight/config.toml`. R59 settings only from the TOML; the options object has
  only `createdUtc` (required: no clock in wasm), `kernel`, `png`; a TOML `n_jobs` has no effect in wasm. R60
  rust_xlsxwriter's `wasm` feature (wasm32 only) is enabled because `Workbook::new` reads the clock; the value is
  overwritten by the fixed 1980-01-01 time (R54), so no output depends on it; without it every wasm run panics.
  R61 per-start results are fixed binary records (floats as bit patterns); `finish` consumes the job and refuses a set
  unless every start is present once with its x0 bit-identical, so arrival order cannot change the selection.
  R62 `runtime_s` is NaN in wasm. R63 plots stay in the wasm build; SVGs equal native except the runtime plot, PDFs
  differ only in svg2pdf's font-subset tag (a hash over usize lengths, 32- vs 64-bit). Not done: a browser run,
  wasm-opt, smooth-mode jobs per CV fold or front point; the wasm-bindgen CLI (0.2.130) is not pinned to the crate's
  0.2.131. Sizes: 15,536,282 bytes after wasm-bindgen, 4.6 MB gzip -9.
- R48-R55 (task 10b, Python wheel, merged 643c21c): R48 `.run()` fits and writes nothing, `.write(dir=None)` writes
  the CLI's files (spec §9 names write separately; cost: users expecting files after run). R49 `from_config` takes a
  file, `from_study` a folder; the wrong kind is refused naming the other. R50 `run()` overrides act like the CLI flags,
  each an `api_override` Warning; the rayon pool is built per run. R51 columns: float64 with NaN; int/bool kept when
  complete, else object; text object with None. R52 `.manifest` is the bundle manifest built in memory; `.warnings`
  lists ptmweight's own Warnings. R53 the fit runs on a worker thread, the caller polls every 50 ms with the GIL
  released, so Ctrl-C raises at once (cost: running starts finish in the background). R54 the workbook's docProps
  created/modified time is fixed at 1980-01-01, the zip epoch: bundle bytes and the manifest sha256 had depended on
  the clock, against spec §5, also in the CLI (cost: Excel shows 1980 as creation date; no static result changes).
  R55 the run-time, override and thread helpers live in core `run.rs`, shared by CLI and Python. Not mirrored: the
  Python tools' RunConfig/load_config/validate*/read_results and the facade methods (listed in the agent report).
- R47 (owner, 2026-12-29): the smooth mode is scale-free (spec §6 S1-S6): λ̂ relative to the curvatures of fit and
  variation; an adaptive front in coordinates normalised by its own ends (replacing the λ grid, the gap factor
  and R45's trend rule, which is withdrawn); line search on differences of Φ; SPG_PG_TOL on the problem's own
  gradient scale (ACCEPTANCE amendment 6); τ = ln(1 + t/t₁) with t₁ from the data; a structural pre-check for
  layers with nothing that can vary. Gate A14 tests it. Why: λ = 1e6·F_static, the gap factor, ulp(Φ), the
  absolute 1 in the tolerance and the 1-minute τ reference each made a result depend on the data's size or the
  time design (Pinto2023 tfopt A9 failures, needless gap fills, a degenerate front solved 23 times). Static mode
  is untouched. Cost if wrong: the defaults of `weight_time_front_tol` (0.02) and `weight_time_lambda_range`
  ([1e-6, 1e6]) set the front's resolution and reach.
- R45 (withdrawn by R47) (owner amendment to spec §6, 2026-12-29): gap fill fires on a jump in ε beyond the local power-law trend of
  the neighbouring intervals, not on a fixed factor. Why: near the static end ε ∝ λ⁻², about 100× per decade of
  the grid, so the factor 10 fired between every pair (10 of 23 Pinto2023 tfopt points were gap fills, 2 of them
  failing A9 where the needed decrease is below ulp(Φ)), filling no non-convex part. Cost if wrong: a real skipped
  region whose jump matches the neighbouring slope is not filled.
- R46 (owner, ACCEPTANCE amendment 5, 2026-12-29): A9's pg tolerance has the floating-point floor PG_FLOOR.
- R35 (tasks 9b-9c, smooth solve; what - why - cost if wrong): (a) Θ is parameter-major (entry p·T + m); a
  shared β (vary = alpha) is stored once. (b) TFOpt's L1 weight on β is s·λ₁/T per t when β varies, s·λ₁ when
  shared (R30's average). (c) SPG_MAXITER = 100000, the line search gives up after 100 backtracks;
  non-convergence is reported per start, never accepted silently. (d) SPG works on the gradient centred per block
  (the same projection and gᵀd in exact arithmetic; it stops the cancellation of O(1) multipliers against the
  round-off of Σd). (e) Perturbed starts: SplitMix keyed (seed, [2, point, start, 0]), independent of threads.
  (f) A front point is the lowest Φ among the KKT-passed starts, else the lowest Φ; `kkt_passed` is the A9 test.
  (g) Augmented Lagrangian (gap fill): at most 50 outer steps, violation tolerance 1e-6·ε, ρ₀ = 0.1·μ₀/ε with μ₀
  log-interpolated from the neighbours, ρ ×10 when the violation shrinks less than 4×, stop when the inner SPG
  fails; pairs with ε = 0 are skipped. (h) The polish minimises F_fit/f₀ s.t. (F_var − ε)/ε ≤ 0, its multiplier
  mapped back as μ = μ′·f₀/ε. (i) The λ = ∞ point takes its KKT flag from the static verdict. (j) R34's shift
  step: full SPG in chunks of 2000 iterations, a shift run after a chunk that does not stop, the result is the
  last full run's; `SPG_PG_TOL` in the λ-relative stop is the A9 tolerance 1e-9·max(1, ‖∇Φ‖∞); in gap fills its
  λ is the AL multiplier estimate (no tightening at 0). (k) `prox_shift` is tested at target sum 0, the only sum
  the shift uses (a general sum s is a rounded double: 1 ulp at |s| ≥ 8). Cost if wrong: speed or reported
  non-convergence, not the gate tolerances.
- R36 (owner, 2026-12-29): with `weight_time_vary = "alpha_beta"` the front is 2-D over (λ_α, λ_β), not one
  curve with λ_β = λ_α (the agent's first ruling, withdrawn): α- and β-variation are separate objectives, and
  equally good fits can split the variation differently. `vary = "alpha"` keeps the 1-D front. Multistarts per
  point give the best optimum and the bands (9d), not extra front points.
- R37-R44 (task 10a, CLI): R37 `run PATH`: a directory is Python's STUDY, a file its `--config`; Python's
  per-setting overrides of `run` are not offered; `load_config` defaults ported (KinOpt's old n_starts 10 and
  jitter 0.20 when absent; TFOpt's LEGACY_DEFAULTS, so a files config without `method` gets `lbfgsb`, which is
  refused). R38 (R32 correction) Python's `run` ignores the config's `plots = false` / `bundle = false`;
  ptmweight keeps the config's value unless the flag is given, and each overriding flag adds a `cli_override`
  Warning; `--kernel` is recorded as `producer.kernel`; `--png` with plots off is refused. R39 `n_jobs` sets the
  rayon pool with joblib's meaning (-1 all cores, 0 refused); `--threads` overrides it (A5: same bits). R40 the
  run time is the clock's or `PTMWEIGHT_CREATED_UTC`'s, validated. R41 examples: NumPy's SeedSequence + PCG64
  reproduced bit for bit; the TFOpt data.xlsx floats with 16 significant digits as openpyxl writes; Parquet
  `string` where pandas writes `large_string`/`null`. R42 `check-bundle` serves both tools (producer from the
  manifest); 1.0/1.1 bundles refused with the Python version that checks them. R43 exit codes as the tools': KinOpt
  1; TFOpt 2 for config/input errors, 1 for an unsuccessful fit or a write failure; check-bundle 0/1; clap errors 2.
  R44 keys `load_config` ignores (`copy_to_ode_data_dir`, `results_dir`) dropped with an `unused_setting` Warning;
  the workbook copy is not ported. Not ported: validate, bundle (building), readout, similarity, entities,
  convert-input2/4, ids-input, figures, network, diagram, app.
- R34 (owner amendment to spec §6, 2026-12-29): the smooth solve adds the common-shift step (including the L1
  prox for varying β) and the λ-relative stop at polished points. Why: A9 failed at large λ (plain SPG pinned
  near 1/λ, ~1e8 iterations to close) and at small λ (multiplier resolution SPG_PG_TOL/‖∇F_var‖ > 1e-4·λ).
  Measured before (experiment 89d7cee, `gates/results/experiment_a9.json`, Xeon E5-2687W v4): shift step 2→0,
  1→0, 1→0, 4→1 failing path points (kinopt default, alpha_beta, tfopt loss 0, tfopt default), tfopt alpha_beta
  4→4 without the L1 prox; tightened stop reached at all 7 small-λ points (≤ 2865 iterations), every multiplier
  then within 1e-4·λ. Multiobjective alternatives (Pascoletti-Serafini, Hillermeier, Fliege-Svaiter) assessed
  and rejected: same stiffness, or no per-point λ/ε/μ.
- R33 (task 8a, KinOpt plots): (a) `norm.ppf` is Wichura's AS241 on libm (no stats crate in spec §8; within
  1e-14 of scipy at the points tested). (b) Corrected (R32): a protein-series β (no psite) is labelled `β_<kinase>`
  and is in its kinase's PCA group and in the distribution, box and CDF plots; KinOpt loses it (its label is NaN
  in pandas, so groupby drops it). (c) Corrected (R32): Goodness_of_Fit's bands are 1.96 / 2.576 × the sample
  standard deviation of fitted − observed; KinOpt uses the spread of the observed values. (d) ▼ is a diamond
  (charton has no down triangle). (e) adjustText not ported: labels beside their points. (f) Ties in stable order
  (as R25). (g) Okabe-Ito and viridis colours, KinOpt's groupings kept. (h) A constant violin is a line at its
  mean. (i) Legends shown or hidden as in KinOpt. (j) Constraint bars on a log axis floored at 1e-13; "sum_k",
  "sum_j" and "mean" for Σ and x̄ (no glyphs in the Inter subset). (k) Lines clipped to the axes (Liang-Barsky).
  Pinto2023: 188 figure names, the reference's PNG list minus t-SNE, identical. Figure values are not checked
  against matplotlib (no gate). Cost if wrong: layout only, except (b) and (c), which are deliberate.
  (l) The shared multistart plot's y ticks are ours (`common::value_ticks`): when they need more than 6
  significant digits the first is an offset named in the axis title, as matplotlib's offset notation (charton
  drew no labels on Pinto2023, where the 64 objectives agree to 10 digits); the "best" label starts at its
  anchor.
- R32 (owner, 2026-12-28): "ptmweight will be correct, and correct predated mistakes." Mistakes inherited from
  KinOpt/TFOpt are corrected, each recorded here with what the tool did. Where a correction would change a static
  result that rule 4 and the gates (A0-A3, A6) hold equal to the tools (equations, objective, defaults, reported
  values), it is listed for the owner before it is made.
- R31 (task 8b, TFOpt plots): (a) `β₀` is written `β0` (the embedded Inter subset has no U+2080). (b) Plotter
  figures read `TfoptReport`'s sheets, not the xlsx read back (same values). (c) Goodness_of_Fit: every finite point outside the 95% band is labelled with its own target, and the band and
  range use the finite pairs (TFOpt tests only the first n flattened points, labelled with the n target names,
  and one missing value removes its lines): corrected by the owner's policy R32.
  (d) charton legends come only from encoded channels: the y = x and ±95/99% lines are labelled at their ends;
  alpha_distribution's legend shows colour, not marker shape. (e) Ties in pandas' `sort_values` keep sheet order
  (as R25). (f) `sns.barplot` with a repeated PSite draws the mean without seaborn's bootstrapped (random) CI bar.
  (g) tab10/Dark2/named colours become Okabe-Ito. (h) Residual_Heatmap and KLD grow 14 px per target (640-4000 px)
  where TFOpt uses 12 in. (i) charton orders categories by first appearance (first at the bottom): the heatmap
  feeds rows reversed and KLD adds an invisible all-rows layer to keep matplotlib's order (the goldens catch a
  charton change). Pinto2023: 92 plot stems, the reference's PNG list minus PCA.png, identical. Cost if wrong:
  layout and labels only, except (c).
- R5 (task 1): θ layout: α of the edges in target order, then b per target (with `baseline_share`), then the β of
  the regulators with several components.

## Done
- 2026-12-28 task 0 (bootstrap). Reference env: `uv venv --python 3.13 .ref-env` (system Python 3.14 has no
  ensurepip, so CLAUDE.md's `python3 -m venv` fails): kinopt 0.14.0, tfopt 0.4.0, jax/jaxlib 0.12.2, jaxopt 0.8.5,
  scipy 1.18.1, numpy 2.5.5, pandas 3.1.2; sdists in `.ref-env/sdists/`. Reference study (owner's choice, the
  smallest network): Pinto2023, from `~/Documents/phoskintime-studies/incoming/Pinto2023.zip`, unpacked to
  `data/Pinto2023/` (ignored; recorded in `data/README.local.md`). Both tools run once with defaults into
  `runs/ref/Pinto2023/` (exit 0). Wall time with both running at the same time on an Intel Xeon E5-2687W v4
  (48 threads, 251 GB, Linux 7.0): kinopt 2:26, peak RSS 0.66 GB; tfopt 1:51, 0.92 GB (includes plots and the
  report; not the A11 measurement). ACCEPTANCE.md confirmed by the owner, unchanged. Git metadata repaired with
  the owner's consent (SHA-256 `origin/main` line in `packed-refs`, the unreadable pack, the dangling
  `origin/HEAD`; `git fsck --full` clean); `crates/ptmweight-py/Cargo.lock` restored.
- 2026-12-28 kit: CLAUDE.md, docs/spec.md, docs/plan.md, ACCEPTANCE.md (proposed), GATES.md; workspace skeleton;
  licences checked (`cargo deny check licenses`: ok).

## Spec corrections
1. (task 1, closed 2026-12-28: owner confirmed; spec §1.1 corrected) Spec §1.1 lists kinopt's `kinase_data_fallback = drop | error | drop_targets`. KinOpt 0.14.0
   (`kinopt/inputs/prepare.py`, `KINASE_DATA_FALLBACKS`) has `drop | error | drop_sites`; `drop_targets` is
   TFOpt's name (`tf_data_fallback`). The source wins: ptmweight uses `drop_sites` for kinopt.

## Open questions for the owner
- (resolved 2027-01-02, owner) Smooth figures: the coordinator's earlier statement that readout tables exist at the
  selected point was wrong (they are static only). Owner chose: the 10 readout figures from the static fit, labelled;
  and direct smooth figures (front trade-off, selection curve, variation along front, keep embeddings; α(t) panels,
  edge × time heat map, β(t) with bounds, top-N varying edges; per-target fit lines, fit gain, both-fit scatter).
- (resolved 2027-01-02: widened, amendment 11) A0 tfopt under amendment 11: 150 of 151. The one left: a TF with no gene symbol in any
  row (its protein row from a bundle), where TFOpt's tf_data record has NaN and ptmweight null. Amendment 11 covers
  only a symbol from an earlier row. Widen it to "TFOpt NaN, ptmweight null, no symbol in any row"?
- (resolved 2027-01-02: keep the correction; A0 gets a written known-difference rule, R120) Gene symbols: TFOpt 0.4.0 replaces an accession's gene symbol with NaN when a later row
  of the same accession has none (every ptmcurve bundle row; a sheet's site row with an empty gene cell). ptmweight
  keeps the symbol. Keep the correction (and A0 records it as a known difference) or reproduce TFOpt?
- (resolved 2027-01-02, owner) Item 4: build `validate` and `entities`/`ids-input`, and TFOpt's 10 readout figures
  (all four groups), drawn during a TFOpt run with the other plots, for static runs and for smooth runs at the
  selected point. Spec text shown and approved 2027-01-02 with two changes: top-N configurable (`[plots] top_n`),
  and the figures keep TFOpt's logic and purpose in ptmweight's own, better layout and style (no figure matching).
  Up to 2 subagents allowed for this build. Other subcommands: not built.
- (open 2027-01-02) TFOpt readout figures on smooth runs: the readout tables exist only for the static (λ = ∞)
  solution (`out::tfopt_bundle::readout_tables`); none are computed at the selected point, and with α(t), β(t)
  they need definitions the tools do not have (contribution, removal, β bound pressure over time). Static runs draw
  the figures; smooth runs draw none.
- (resolved 2027-01-02, owner) A14 refined, L1 and refined-L1 reruns with the selected-point part: not now.
- (resolved 2026-12-29: added, ACCEPTANCE amendment 4) Gate A13 in ACCEPTANCE.
- (resolved 2026-12-29: R45 gap trigger, ACCEPTANCE amendment 5 floor) A9 on Pinto2023 tfopt.
- (resolved 2026-12-28: correct it, R32) TFOpt's Goodness_of_Fit labels outliers wrongly.
- (resolved 2026-12-28: owner chose the floor; `reconstruction_max_error` also passes within 1e-12 absolute)
  `gates/analysis_tfopt.py`, softplus case: `reconstruction_max_error` of one target is 2.2e-16
  in TFOpt's analysis of our run and 0 in ours (TFOpt's glibc softplus is one ulp from our libm softplus, which
  A5 needs). A relative 1e-9 test cannot pass a residual at 0. Keep the case as fail, or allow an absolute floor
  (e.g. 1e-12) for residual columns?
- (resolved 2026-12-28: A10 reference = bisection, ACCEPTANCE amendment 2; R15 confirmed)
(none)
