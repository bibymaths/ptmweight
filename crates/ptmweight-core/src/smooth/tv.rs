//! The proximal step of the L1 variation (spec §6 `weight_time_variation = "l1"`, ACCEPTANCE amendment 10):
//!
//! ```text
//! prox(v) = argmin_x ½‖x − v‖² + a·g(x) + Σ_r Σ_m w_{r,m} |x[i_r + m + 1] − x[i_r + m]|
//! ```
//!
//! g = c|x| + I_C (the domain's blocks: sums, bounds, loss 5's L1 weights), whose prox `primal` is given;
//! w_{r,m} = scale · rows[r].1 · inv_dtau[m]; row r occupies x[i_r .. i_r + t] (Θ is parameter-major).
//! Solved by accelerated Chambolle–Pock (Chambolle and Pock 2011, algorithm 2, γ = 1: the objective is
//! 1-strongly convex), K the row-wise difference operator (‖K‖ ≤ 2), dual u with |u_{r,m}| ≤ w_{r,m}.
//! Hand-rolled (CLAUDE.md rule 9: a projection, like the block prox-projection).

/// The variation rows of Θ.
#[derive(Debug, Clone, PartialEq)]
pub struct TvRows {
    /// Times per row.
    pub t: usize,
    /// 1/Δτ_m, m = 0..t−1.
    pub inv_dtau: Vec<f64>,
    /// (first index of the row in x, weight factor: λ_α or λ_β of the row's component).
    pub rows: Vec<(usize, f64)>,
}

/// The dual iterate, kept between calls as a warm start (rows.len()·(t − 1) entries; empty: start from 0).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TvState {
    pub u: Vec<f64>,
}

/// What a call did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TvResult {
    /// Duality gap at the returned x (≥ 0; ‖x − x*‖₂ ≤ √(2·gap) by strong convexity).
    pub gap: f64,
    pub iterations: usize,
}

/// `out` = prox(v) above. `primal(z, s, y)`: y = argmin ½‖y − z‖² + s·g(y) (s ≥ 0). `hval(x)` = Σ cᵢ|xᵢ| (g without
/// its indicator). Stops when √(2·gap) ≤ `tol` or after `max_iter` iterations. `out` is always feasible (an output
/// of `primal`).
#[allow(clippy::too_many_arguments)]
pub fn prox_tv(
    v: &[f64],
    a: f64,
    tv: &TvRows,
    scale: f64,
    primal: &dyn Fn(&[f64], f64, &mut [f64]),
    hval: &dyn Fn(&[f64]) -> f64,
    tol: f64,
    max_iter: usize,
    state: &mut TvState,
    out: &mut [f64],
) -> TvResult {
    let _ = (v, a, tv, scale, primal, hval, tol, max_iter, state, out);
    todo!("phase 1, agent A")
}

/// Σ_r Σ_m factor_r · inv_dtau_m · |x[i_r + m + 1] − x[i_r + m]| (scale 1): F_α¹ + F_β¹ weighted by their λ.
pub fn tv_value(x: &[f64], tv: &TvRows) -> f64 {
    let _ = (x, tv);
    todo!("phase 1, agent A")
}
