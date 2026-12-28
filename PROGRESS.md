# PROGRESS

## Now
Task 1 (model and config).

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
(none)

## Open questions for the owner
(none)
