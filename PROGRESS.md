# PROGRESS

## Now
Task 0 (bootstrap) in progress. Reference env built 2026-12-28 with `uv venv --python 3.13 .ref-env` (system
Python 3.14 has no ensurepip): kinopt 0.14.0, tfopt 0.4.0, jax/jaxlib 0.12.2, jaxopt 0.8.5, scipy 1.18.1,
numpy 2.5.5, pandas 3.1.2. Sdists unpacked in `.ref-env/sdists/`. ACCEPTANCE.md confirmed by the owner 2026-12-28
(no amendments). Git metadata repaired with the owner's consent 2026-12-28: removed the SHA-256 `origin/main` line
from `packed-refs`, the unreadable pack (0 usable objects) and the dangling `origin/HEAD`; `git fsck --full` clean.
Restored `crates/ptmweight-py/Cargo.lock`. Waiting on the owner: study paths.

Earlier: task 0 not started. The skeleton builds natively and for wasm32; `tests/basin_slsqp.rs` passes
(2026-12-28).

## Done
- 2026-12-28 kit: CLAUDE.md, docs/spec.md, docs/plan.md, ACCEPTANCE.md (proposed), GATES.md; workspace skeleton;
  licences checked (`cargo deny check licenses`: ok).

## Spec corrections
(none)

## Open questions for the owner
- Paths of the reference studies (task 0).
