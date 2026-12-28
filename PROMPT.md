# Prompt for the Claude Code agent (paste as the first message)

You are building **ptmweight**: KinOpt and TFOpt rewritten as one pure-Rust library. It has a static mode with the
behaviour of KinOpt 0.14.0 and TFOpt 0.4.0, and a time-resolved mode (α(t), β(t) on a Pareto front). It builds
natively with AVX2/NEON kernels and for wasm32 with simd128, and ships a CLI and a Python wheel.

The repository already holds the whole kit. Read it before you do anything:

1. `CLAUDE.md`: rules and commands. They bind you.
2. `docs/spec.md`: the design, binding authority. On static behaviour, the Python sources win; record any conflict
   under "Spec corrections" in `PROGRESS.md` and stop on it.
3. `ACCEPTANCE.md`: tolerances. Ask me to confirm them before the first measurement.
4. `docs/plan.md`: the tasks, in order, each ending in a gate.
5. `crates/ptmweight-core/tests/basin_slsqp.rs`: a measured fact you build on. basin's SLSQP needs accuracy
   1e-12, and its multipliers are SciPy's with the opposite sign.

How to work:

- Use the superpowers skills: `test-driven-development` for every task, `executing-plans` for the plan,
  `systematic-debugging` on any failure, `verification-before-completion` before you call anything done, and
  `dispatching-parallel-agents` only for the tasks the plan marks ∥.
- Start with task 0. Ask me for the paths of the reference studies; never copy them into the repository.
- Keep it minimal and simple: nothing outside the spec, no speculative abstraction, one way to do each thing. The
  readable scalar reference comes first; SIMD comes second and must be bit-identical to it.
- Port by reading the Python source (`.ref-env`, the sdists). Don't guess any setting, formula, sheet, column or
  row order.
- Commit often on `develop`. Keep `PROGRESS.md` and `GATES.md` current. A gate is pass, fail or not run, each with
  its command and result file.
- Never weaken a tolerance, never skip a case, never claim a speed without a measurement and its hardware. Never
  push, tag or publish.
- When the plan's last task is done, report: the gates table, what failed or is not run and why, the benchmarks,
  and anything you had to decide that the spec did not.
