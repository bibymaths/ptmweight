//! ptmweight-core: KinOpt and TFOpt as one Rust library (static and time-resolved weights).
//!
//! The binding design is `docs/spec.md`; the tolerances are `ACCEPTANCE.md`. Modules are added by `docs/plan.md`.
#![forbid(unsafe_op_in_unsafe_fn)]

/// basin's SLSQP accuracy (Kraft's `acc`, SciPy's `ftol`) of the `kinopt` preset: KinOpt 0.14.0 `SLSQP_FTOL`.
/// basin's default (1e-6) stops short of a KKT point on KinOpt-shaped problems (tests/basin_slsqp.rs).
pub const KINOPT_SLSQP_ACCURACY: f64 = 1e-12;
/// Iteration cap of both presets (KinOpt `SLSQP_MAXITER`, TFOpt `SLSQP_MAXITER`).
pub const SLSQP_MAXITER: u64 = 20_000;

pub mod analysis;
pub mod config;
pub mod examples;
pub mod inputs;
pub mod job;
pub mod kernels;
pub mod objective;
pub mod out;
pub mod pchip;
#[cfg(feature = "plots")]
pub mod plots;
pub mod presets;
pub mod problem;
pub mod progress;
pub mod rng;
pub mod run;
pub mod smooth;
pub mod solve;
pub mod synthetic;
pub mod vfs;
pub mod warning;
