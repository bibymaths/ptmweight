//! KinOpt (kinase → phosphosite) and TFOpt (TF → mRNA) as one Rust library: static and time-resolved weights.
//!
//! For every target (a phosphosite or an mRNA) ptmweight estimates how much each of its regulators (kinases or
//! transcription factors) contributes, α, summing to one per target; and for every regulator how its protein and
//! site series combine into its activity, β, summing to one per regulator:
//!
//! ```text
//! A_j(t) = Σ_s β_js(t) X_js(t)            ŷ_k(t) = g(b_k(t) + Σ_j α_kj(t) A_j(t))
//! ```
//!
//! - **Static mode** has the behaviour of KinOpt 0.14.0 and TFOpt 0.4.0: the same equations, objective, losses,
//!   penalties, constraints, bounds and defaults, the same workbook sheets, tables and run bundles (contract 1.2),
//!   in the Python tools' row and parameter order.
//! - **Smooth mode** (`weight_time_mode = "smooth"`) fits α(t) (and β(t)) on a fit-versus-variation Pareto front,
//!   picks one point by cross-validation or the knee, and writes contract 1.3 ([`smooth`]).
//!
//! # A whole run
//!
//! [`run`] does what the `ptmweight` command line does: it reads a config.toml or a study folder as the Python
//! tool does, fits, and writes the results folder.
//!
//! ```no_run
//! use std::path::Path;
//! use ptmweight_core::kernels::Kernel;
//! use ptmweight_core::out::WriteOptions;
//! use ptmweight_core::run;
//!
//! let plan = run::kinopt_plan(Path::new("demo/config.toml"), None)?;
//! let opts = WriteOptions { created_utc: "2027-01-01T00:00:00Z", png: false, progress: None };
//! let outcome = run::run_kinopt(&plan, Kernel::auto(), &plan.warnings, &opts)?;
//! println!("best objective {} (start {})", outcome.best_objective, outcome.selected_start);
//! # Ok::<(), ptmweight_core::run::RunError>(())
//! ```
//!
//! [`run::fit_kinopt`] and [`run::fit_tfopt`] fit without writing.
//!
//! # Layout
//!
//! Inputs ([`inputs`], [`config`]) become one layer ([`problem`]: padded series rows and CSR structure). The
//! objective ([`objective`]) runs on the [`kernels`]: a scalar reference, AVX2, NEON and simd128, bit-identical to
//! each other. [`solve`] runs the multistart SLSQP with its KKT verdict, [`presets`] sets up each tool's starts,
//! bounds and losses, and [`smooth`] adds the time-resolved front. [`out`] writes the workbook, the run bundle and
//! the network exports, and `plots` (feature `plots`) draws the figures.
//!
//! # Features
//!
//! - `std` (default);
//! - `native` (default): rayon over the starts; results do not depend on the thread count;
//! - `plots`: the figures and the smooth-mode embeddings;
//! - `wasm`: the wasm32 build used by `ptmweight-wasm`.
//!
//! Every change the library makes to its input is a [`warning::Warning`], listed in the run's manifest.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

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
pub mod validate;
pub mod vfs;
pub mod warning;
