# ptmweight

KinOpt (kinase → phosphosite) and TFOpt (TF → mRNA) as one Rust library: static weights with the behaviour of
KinOpt 0.14.0 and TFOpt 0.4.0, and time-resolved weights α(t), β(t) on a fit-versus-variation Pareto front.
Native (AVX2/NEON), WebAssembly (simd128), CLI and Python.

Status: in development; see `PROGRESS.md` and `GATES.md`. Design: `docs/spec.md`.

TFOpt's original core implementation is by Philomina Lillie Normann.
