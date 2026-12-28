# PROGRESS

## Now
Task 1 (model and config): `config` (both `RunConfig`s, smooth settings, §0 refusals) and `problem` (padded rows,
CSR) done with tests.
Task 2 (inputs): 2a kinopt and 2b tfopt running in parallel (worktrees). PCHIP done (A1-pchip pass).
Task 3 (objective, scalar): objective + analytic gradient done; A2 num-dual pass; A1 waits for task 2.
Task 4 (kernels): avx2, neon, simd128 + dispatch; A4 avx2 and simd128 pass, neon compiled only (not run).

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
(none)
