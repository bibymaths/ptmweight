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
    /// The `scale` of the call that left `u` (0: none). u* scales with it (|u| ≤ w ∝ scale), so a warm start from a
    /// call with another scale is rescaled.
    pub scale: f64,
}

/// What a call did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TvResult {
    /// Duality gap at the returned x (≥ 0; ‖x − x*‖₂ ≤ √(2·gap) by strong convexity).
    pub gap: f64,
    pub iterations: usize,
}

/// `out` = prox(v) above. `primal(z, s, y)`: y = argmin ½‖y − z‖² + s·g(y) (s ≥ 0). `hval(x)` = Σ cᵢ|xᵢ| (g without
/// its indicator; not needed by this gap). `out` is x_u = primal(v − Kᵀu, a), always feasible: it converges far faster
/// than the primal iterate, whose error falls only like 1/iterations.
///
/// Stops when √(2·gap) ≤ `tol`, after `max_iter` iterations, or at a fixed point: x_u and u both still (`STALL`) over
/// `STALL_EVERY` iterations that began with x = x_u. With u fixed and x = x_u the primal step returns x_u, and u
/// unchanged under the dual step at x̄ = x_u is the dual's optimality condition, so that is a saddle point to `STALL`.
/// x_u and u still without that start is not enough (u can sit on its clip while x is on its way: the unit tests
/// stopped there with errors to 1.5e-3), so it restarts from x_u instead. The fixed point is the stop in practice: the
/// gap is a loose bound (in the unit tests √(2·gap) stays near 1e-6 to 1e-4 while x_u is exact to about 1e-13).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    let _ = hval;
    let n = v.len();
    let d = tv.t.saturating_sub(1);
    let w: Vec<f64> = tv
        .rows
        .iter()
        .flat_map(|&(_, f)| tv.inv_dtau.iter().map(move |&h| scale * f * h))
        .collect();
    let mut u = core::mem::take(&mut state.u);
    if u.len() != w.len() {
        u = vec![0.0; w.len()];
    } else if state.scale > 0.0 && state.scale != scale {
        let r = scale / state.scale;
        u.iter_mut().for_each(|um| *um *= r);
    }
    for (um, &wm) in u.iter_mut().zip(&w) {
        *um = um.clamp(-wm, wm);
    }
    // z = v − Kᵀu, x_u = primal(z, a)
    let (mut z, mut xu) = (v.to_vec(), vec![0.0; n]);
    let at_dual = |u: &[f64], z: &mut [f64], xu: &mut [f64]| {
        z.copy_from_slice(v);
        sub_kt(u, tv, 1.0, z);
        primal(z, a, xu);
    };
    at_dual(&u, &mut z, &mut xu);
    let mut x = xu.clone();
    let mut last = xu.clone();
    let mut last_u = u.clone();
    let (mut bar, mut next, mut y) = (x.clone(), vec![0.0; n], vec![0.0; n]);
    let (mut tau, mut sigma) = (0.5, 0.5);
    let (mut iterations, mut restart_at, mut force) = (0, 0, false);
    loop {
        if iterations % CHECK == 0 || iterations >= max_iter {
            at_dual(&u, &mut z, &mut xu);
            let gap = gap(tv, &w, &u, &xu);
            // A fixed point (x_u, u) of the iteration: both still over a window that began with x = x_u. Still
            // without that start is not enough (u can sit on its clip while x is still on its way): restart then.
            let mut stalled = false;
            if iterations > 0 && iterations % STALL_EVERY == 0 {
                let still = xu.iter().zip(&last).all(|(a, b)| (a - b).abs() <= STALL)
                    && u.iter()
                        .zip(&last_u)
                        .zip(&w)
                        .all(|((a, b), &wm)| (a - b).abs() <= STALL * wm.max(1.0));
                stalled = still && restart_at + STALL_EVERY == iterations;
                force = still && !stalled;
                last.copy_from_slice(&xu);
                last_u.copy_from_slice(&u);
            }
            if (2.0 * gap).sqrt() <= tol || stalled || iterations >= max_iter {
                out.copy_from_slice(&xu);
                state.scale = scale;
                state.u = u;
                return TvResult { gap, iterations };
            }
        }
        if iterations % RESTART == 0 || force {
            (force, restart_at) = (false, iterations);
            (tau, sigma) = (0.5, 0.5);
            x.copy_from_slice(&xu);
            bar.copy_from_slice(&xu);
        }
        for (r, &(i, _)) in tv.rows.iter().enumerate() {
            for m in 0..d {
                let k = r * d + m;
                u[k] = (u[k] + sigma * (bar[i + m + 1] - bar[i + m])).clamp(-w[k], w[k]);
            }
        }
        // the prox of τf: primal((τv + x − τKᵀu)/(1 + τ), aτ/(1 + τ))
        for (yi, (&xi, &vi)) in y.iter_mut().zip(x.iter().zip(v)) {
            *yi = xi + tau * vi;
        }
        sub_kt(&u, tv, tau, &mut y);
        for yi in y.iter_mut() {
            *yi /= 1.0 + tau;
        }
        primal(&y, a * tau / (1.0 + tau), &mut next);
        let theta = 1.0 / (1.0 + 2.0 * tau).sqrt();
        tau *= theta;
        sigma /= theta;
        for ((b, &new), &old) in bar.iter_mut().zip(&next).zip(&x) {
            *b = new + theta * (new - old);
        }
        core::mem::swap(&mut x, &mut next);
        iterations += 1;
    }
}

/// Iterations between two evaluations of the duality gap.
const CHECK: usize = 10;
/// Iterations between two restarts of the step sizes from x_u (a multiple of `STALL_EVERY`). Without them σ grows like
/// the iteration count and amplifies rounding.
const RESTART: usize = 500;
/// x_u has stopped moving: no entry changed by more than this over one restart period.
const STALL: f64 = 1e-12;
/// Iterations between two fixed-point checks (a multiple of `CHECK`; 10 = `CHECK`). Measured on the fixture's L1 solves
/// (AMD EPYC 7451): the same SPG paths as checking every 500 iterations, 4–17× less time.
const STALL_EVERY: usize = 10;

/// z ← z − s·Kᵀu.
fn sub_kt(u: &[f64], tv: &TvRows, s: f64, z: &mut [f64]) {
    let d = tv.t.saturating_sub(1);
    for (r, &(i, _)) in tv.rows.iter().enumerate() {
        for m in 0..d {
            let su = s * u[r * d + m];
            z[i + m] += su;
            z[i + m + 1] -= su;
        }
    }
}

/// The duality gap at x = x_u = primal(v − Kᵀu, a): every other term of P(x) − D(u) vanishes there, leaving
/// Σ (w|Kx| − u·Kx), each term ≥ 0 (|u| ≤ w), so nothing cancels.
fn gap(tv: &TvRows, w: &[f64], u: &[f64], x: &[f64]) -> f64 {
    let d = tv.t.saturating_sub(1);
    let mut s = 0.0;
    for (r, &(i, _)) in tv.rows.iter().enumerate() {
        for m in 0..d {
            let k = r * d + m;
            let kx = x[i + m + 1] - x[i + m];
            s += w[k] * kx.abs() - u[k] * kx;
        }
    }
    s
}

/// Σ_r Σ_m factor_r · inv_dtau_m · |x[i_r + m + 1] − x[i_r + m]| (scale 1): F_α¹ + F_β¹ weighted by their λ.
pub fn tv_value(x: &[f64], tv: &TvRows) -> f64 {
    tv.rows
        .iter()
        .map(|&(i, f)| {
            x[i..i + tv.t]
                .windows(2)
                .zip(&tv.inv_dtau)
                .map(|(p, &h)| f * h * (p[1] - p[0]).abs())
                .sum::<f64>()
        })
        .sum()
}
