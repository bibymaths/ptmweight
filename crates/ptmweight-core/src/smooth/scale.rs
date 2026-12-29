//! The problem's own scales (spec §6 S1, S4, S6; ACCEPTANCE amendments 5 and 6).
//!
//! F_α = Σ_rows Σₘ ((x_{m+1} − xₘ)/Δτₘ)² has, on every row, the Hessian 2L with L the weighted path Laplacian on t
//! (weights wₘ = 1/Δτₘ²), and nothing between rows. The tangent space of the constraints (Σ = 1 per block and t)
//! projects within a block at each t, which commutes with L acting on t; so on a block of ≥ 2 free coordinates the
//! restricted Hessian has the eigenvalues of 2L, and C_α = 2·λ_max(L) when some α ∪ {b} block has two free
//! coordinates (else 0); C_β likewise over the time-varying β blocks. λ_max(L) of the symmetric tridiagonal L is
//! found by bisection on Sturm counts to the last bit (exact in the sense of the spec: no iteration tolerance).
//!
//! C_fit: the largest eigenvalue of ∇²F_fit at the static point tiled, on the same tangent space, by power
//! iteration (at most `POWER_STEPS`, stop at relative change ≤ `POWER_TOL`) on central differences of the analytic
//! gradient with step `HV_STEP` along unit vectors, from the fixed start vᵢ = 1 + (i mod 7)/7, projected (ruling
//! R48). Θ is dimensionless (weights), so the step is too.
use crate::smooth::objective::{SmoothObjective, Vary};

pub const POWER_STEPS: usize = 50;
pub const POWER_TOL: f64 = 1e-6;
/// Central-difference step of the Hessian-vector products (ruling R48).
pub const HV_STEP: f64 = 1e-5;
/// ε_mach of ACCEPTANCE amendment 5.
pub const EPS_MACH: f64 = f64::EPSILON;

/// The scales of a smooth problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scales {
    pub c_fit: f64,
    pub c_alpha: f64,
    /// 0 with vary = alpha (β shared).
    pub c_beta: f64,
    /// S of S4: ‖∇F_fit(θ_static)‖∞, else F_static, else 1.
    pub s: f64,
    /// ‖∇²F_α‖∞ and ‖∇²F_β‖∞ (max absolute row sum, for PG_FLOOR).
    pub hess_inf_alpha: f64,
    pub hess_inf_beta: f64,
    /// Directions that can vary over t (S6).
    pub directions: usize,
    pub power_steps: usize,
}

/// The weights wₘ = 1/Δτₘ².
fn weights(so: &SmoothObjective) -> Vec<f64> {
    so.dtau().iter().map(|d| 1.0 / (d * d)).collect()
}

/// λ_max of the weighted path Laplacian L (diagonal w_{m−1} + wₘ, off-diagonal −wₘ) by Sturm bisection.
pub fn laplacian_max_eig(w: &[f64]) -> f64 {
    let t = w.len() + 1;
    let diag: Vec<f64> = (0..t)
        .map(|m| (if m > 0 { w[m - 1] } else { 0.0 }) + if m < w.len() { w[m] } else { 0.0 })
        .collect();
    // the number of eigenvalues below x (Sturm sequence of the LDLᵀ pivots)
    let count = |x: f64| {
        let mut n = 0;
        let mut q = diag[0] - x;
        if q < 0.0 {
            n += 1;
        }
        for m in 1..t {
            let e2 = w[m - 1] * w[m - 1];
            let qq = if q == 0.0 { f64::MIN_POSITIVE } else { q };
            q = diag[m] - x - e2 / qq;
            if q < 0.0 {
                n += 1;
            }
        }
        n
    };
    // Gershgorin: all eigenvalues in [0, max row sum]
    let (mut lo, mut hi) = (0.0f64, (0..t).map(|m| 2.0 * diag[m]).fold(0.0, f64::max));
    if hi == 0.0 {
        return 0.0;
    }
    while hi - lo > 0.0 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if count(mid) >= t {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// ‖∇²F‖∞ of the variation on the τ grid: the max absolute row sum of 2L, 4·maxₘ(w_{m−1} + wₘ).
pub fn hess_inf(so: &SmoothObjective) -> f64 {
    let w = weights(so);
    (0..=w.len())
        .map(|m| {
            4.0 * ((if m > 0 { w[m - 1] } else { 0.0 }) + if m < w.len() { w[m] } else { 0.0 })
        })
        .fold(0.0, f64::max)
}

/// The free coordinates of a block (lower < upper); its directions within one time are their number less 1.
fn free(so: &SmoothObjective, b: &crate::smooth::objective::Block) -> Vec<usize> {
    let (lo, hi) = (so.lower(), so.upper());
    b.idx.iter().copied().filter(|&i| lo[i] < hi[i]).collect()
}

/// v projected on the tangent space: minus its mean over each block's free coordinates; 0 on fixed ones.
fn project(so: &SmoothObjective, v: &mut [f64]) {
    for b in so.blocks() {
        let f = free(so, b);
        b.idx.iter().for_each(|&i| {
            if !f.contains(&i) {
                v[i] = 0.0
            }
        });
        if f.len() < 2 {
            f.iter().for_each(|&i| v[i] = 0.0);
            continue;
        }
        let m = f.iter().map(|&i| v[i]).sum::<f64>() / f.len() as f64;
        f.iter().for_each(|&i| v[i] -= m);
    }
}

/// The scales at the static point θ (static layout).
pub fn scales(so: &SmoothObjective, theta_static: &[f64]) -> Scales {
    let t = so.n_times();
    let x = so.tile(theta_static);
    let lmax = 2.0 * laplacian_max_eig(&weights(so));
    let h_inf = hess_inf(so);
    // S6: directions that can vary over t, one count per time-varying group (its block at t = 0)
    let mut directions = 0;
    let (mut any_alpha, mut any_beta) = (false, false);
    let n_alpha_rows = so.objective().layer().n_alpha() * t;
    for b in so.blocks() {
        let i0 = b.idx[0];
        if so.is_shared(i0) || i0 % t != 0 {
            continue;
        }
        let d = free(so, b).len().saturating_sub(1);
        directions += d;
        if d > 0 {
            if i0 < n_alpha_rows {
                any_alpha = true;
            } else {
                any_beta = true;
            }
        }
    }
    let c_alpha = if any_alpha { lmax } else { 0.0 };
    let c_beta = if any_beta && so.vary() == Vary::AlphaBeta {
        lmax
    } else {
        0.0
    };
    // S4: S = ‖∇F_fit(θ_static)‖∞ on Θ, else F_static, else 1
    let mut sw = so.workspace();
    let mut g = vec![0.0; x.len()];
    let f_static = so.eval(&x, (0.0, 0.0), Some(&mut g), &mut sw).fit;
    let gs = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let s = if gs > 0.0 {
        gs
    } else if f_static > 0.0 {
        f_static
    } else {
        1.0
    };
    // C_fit by power iteration on the tangent space
    let n = x.len();
    let mut v: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64 / 7.0).collect();
    project(so, &mut v);
    let (mut gp, mut gm, mut xp, mut xm) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut c_fit = 0.0;
    let mut steps = 0;
    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
    let nv = norm(&v);
    if directions > 0 && nv > 0.0 {
        v.iter_mut().for_each(|a| *a /= nv);
        while steps < POWER_STEPS {
            steps += 1;
            for i in 0..n {
                xp[i] = x[i] + HV_STEP * v[i];
                xm[i] = x[i] - HV_STEP * v[i];
            }
            so.eval(&xp, (0.0, 0.0), Some(&mut gp), &mut sw);
            so.eval(&xm, (0.0, 0.0), Some(&mut gm), &mut sw);
            let mut hv: Vec<f64> = (0..n).map(|i| (gp[i] - gm[i]) / (2.0 * HV_STEP)).collect();
            project(so, &mut hv);
            let rq: f64 = (0..n).map(|i| v[i] * hv[i]).sum();
            let nh = norm(&hv);
            let done = (rq - c_fit).abs() <= POWER_TOL * rq.abs();
            c_fit = rq;
            if nh == 0.0 {
                c_fit = 0.0;
                break;
            }
            hv.iter_mut().for_each(|a| *a /= nh);
            v = hv;
            if done {
                break;
            }
        }
    }
    Scales {
        c_fit: c_fit.max(0.0),
        c_alpha,
        c_beta,
        s,
        hess_inf_alpha: if any_alpha { h_inf } else { 0.0 },
        hess_inf_beta: if c_beta > 0.0 { h_inf } else { 0.0 },
        directions,
        power_steps: steps,
    }
}

impl Scales {
    /// S6: the front is the static point alone (with the reason) when nothing can vary over t or a scale is 0.
    pub fn degenerate(&self) -> Option<String> {
        if self.directions == 0 {
            Some("no weight can vary over t (every time-varying block has fewer than two free coordinates)".into())
        } else if self.c_alpha == 0.0 {
            Some("the α variation has no curvature on the constraints (C_α = 0)".into())
        } else if self.c_fit == 0.0 {
            Some(
                "the fit has no curvature on the constraints at the static point (C_fit = 0)"
                    .into(),
            )
        } else {
            None
        }
    }

    /// λ_α (λ_β) from the dimensionless λ̂ (S1): λ̂·C_fit/C_α.
    pub fn lambda(&self, hat: (f64, f64)) -> (f64, f64) {
        (
            hat.0 * self.c_fit / self.c_alpha,
            if self.c_beta > 0.0 {
                hat.1 * self.c_fit / self.c_beta
            } else {
                0.0
            },
        )
    }

    /// PG_FLOOR = ε_mach·‖θ‖∞·(λ_α‖∇²F_α‖∞ + λ_β‖∇²F_β‖∞) (amendment 5).
    pub fn pg_floor(&self, x: &[f64], lam: (f64, f64)) -> f64 {
        let xi = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let lb = if lam.1.is_finite() { lam.1 } else { 0.0 };
        EPS_MACH * xi * (lam.0 * self.hess_inf_alpha + lb * self.hess_inf_beta)
    }
}
