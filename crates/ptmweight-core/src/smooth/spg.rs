//! Proximal spectral projected gradient (spec §6): Birgin, Martínez and Raydan's SPG2 (SIAM J. Optim. 10, 2000)
//! with the Barzilai–Borwein step clipped to [1e-30, 1e30] and the non-monotone line search with memory M = 10, in
//! proximal form for an L1 term h (the line-search decrease is Δ = ∇fᵀd + h(x + d) − h(x), Tseng and Yun 2009).
//!
//! Every entry of Θ lies in one block whose entries sum to 1, so the prox-projection of x − σg and the products gᵀd,
//! sᵀy (d and s sum to 0 per block) are unchanged when g is shifted by a constant per block. SPG uses g centred on its
//! block means: the uncentred products cancel the blocks' O(1) multipliers against the round-off of Σd and lose the
//! decrease when the steps are small (large λ).
//!
//! Stop when ‖P(x − ∇f) − x‖∞ ≤ SPG_PG_TOL = 1e-9·max(1, ‖∇Φ‖∞) (ACCEPTANCE A9), P the prox-projection with unit
//! step and ∇Φ = ∇f + c·sign(x) on the L1 entries (sign(0) = 1, JAX's |·|′); never accept anything else: a run that
//! reaches `SPG_MAXITER` or whose line search fails returns with that status.
use crate::smooth::objective::{Domain, SmoothWorkspace};

/// ACCEPTANCE A9: the projected-gradient tolerance is this times max(1, ‖∇Φ‖∞).
pub const SPG_PG_TOL: f64 = 1e-9;
/// Iteration cap of one SPG run (ruling R31).
pub const SPG_MAXITER: usize = 100_000;
const STEP_MIN: f64 = 1e-30;
const STEP_MAX: f64 = 1e30;
const MEMORY: usize = 10;
const GAMMA: f64 = 1e-4;
const SIGMA1: f64 = 0.1;
const SIGMA2: f64 = 0.9;
/// Backtracking steps of one line search before it is reported as failed.
const MAX_BACKTRACK: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpgStatus {
    /// The stop test passed (the A9 test, or the λ-relative stop where it is tighter).
    Converged,
    /// `SPG_MAXITER` iterations without passing it.
    MaxIter,
    /// The line search found no acceptable step.
    LineSearch,
}

impl SpgStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            SpgStatus::Converged => "converged",
            SpgStatus::MaxIter => "iteration limit",
            SpgStatus::LineSearch => "line search failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpgResult {
    pub x: Vec<f64>,
    /// Φ at x.
    pub phi: f64,
    /// ‖P(x − ∇f) − x‖∞ at x.
    pub pg: f64,
    /// SPG_PG_TOL·max(1, ‖∇Φ‖∞) at x (the A9 test is pg ≤ tol).
    pub tol: f64,
    /// The stop SPG used at x: tol, or less at polished points (λ-relative stop, R34).
    pub stop_tol: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub status: SpgStatus,
}

/// ‖P(x − g) − x‖∞ and SPG_PG_TOL·max(S, ‖g + c·sign(x)‖∞) (S4; S = 1 until set), with `buf` and `out` as scratch. P(x − g) is taken
/// with g centred per block (`Domain::center`), which leaves it unchanged in exact arithmetic.
pub fn pg_test(
    so: &Domain,
    x: &[f64],
    g: &[f64],
    buf: &mut [f64],
    out: &mut [f64],
    sw: &mut SmoothWorkspace,
) -> (f64, f64) {
    so.center(g, out);
    for i in 0..x.len() {
        buf[i] = x[i] - out[i];
    }
    so.prox(buf, 1.0, out, sw);
    let c = so.l1_weights();
    let (mut pg, mut gn) = (0.0f64, 0.0f64);
    for i in 0..x.len() {
        pg = pg.max((out[i] - x[i]).abs());
        let s = if x[i] >= 0.0 { 1.0 } else { -1.0 };
        gn = gn.max((g[i] + c[i] * s).abs());
    }
    (pg, SPG_PG_TOL * gn.max(so.scale()))
}

/// Minimise Φ = f + h over the blocks of `so` from `x0` (projected first). `value(x, grad)` returns Φ(x) and, with
/// `grad`, writes ∇f (the smooth part).
pub fn spg<F>(
    so: &Domain,
    x0: &[f64],
    value: F,
    max_iter: usize,
    sw: &mut SmoothWorkspace,
) -> SpgResult
where
    F: FnMut(&[f64], Option<&mut [f64]>, &mut SmoothWorkspace) -> f64,
{
    spg_tol(so, x0, value, max_iter, None, sw)
}

/// A stop tolerance as a function of x (the λ-relative stop at polished points, R34).
pub type Stop<'a> = Option<&'a dyn Fn(&[f64]) -> f64>;

/// `spg` stopping at pg ≤ min(tol, stop(x)) when `stop` is given (the λ-relative stop at polished points, R34).
pub fn spg_tol<F>(
    so: &Domain,
    x0: &[f64],
    mut value: F,
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> SpgResult
where
    F: FnMut(&[f64], Option<&mut [f64]>, &mut SmoothWorkspace) -> f64,
{
    let n = x0.len();
    let mut x = vec![0.0; n];
    so.prox(x0, 0.0, &mut x, sw);
    let (mut g, mut gn, mut xn) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut gc, mut gnc) = (vec![0.0; n], vec![0.0; n]);
    let (mut buf, mut p) = (vec![0.0; n], vec![0.0; n]);
    let mut f = value(&x, Some(&mut g), sw);
    so.center(&g, &mut gc);
    let mut evaluations = 1;
    let mut hist = [f64::NEG_INFINITY; MEMORY];
    hist[0] = f;
    let mut h_x = so.h(&x);
    let mut sigma = 0.0;
    let mut it = 0;
    loop {
        let (pg, tol) = pg_test(so, &x, &g, &mut buf, &mut p, sw);
        let stop_tol = stop.map_or(tol, |st| st(&x).min(tol));
        macro_rules! done {
            ($status:expr) => {
                SpgResult {
                    x: x.clone(),
                    phi: f,
                    pg,
                    tol,
                    stop_tol,
                    iterations: it,
                    evaluations,
                    status: $status,
                }
            };
        }
        if pg <= stop_tol {
            return done!(SpgStatus::Converged);
        }
        if it >= max_iter {
            return done!(SpgStatus::MaxIter);
        }
        if it == 0 {
            sigma = (1.0 / pg).clamp(STEP_MIN, STEP_MAX);
        }
        // d = P_σ(x − σ g) − x
        for i in 0..n {
            buf[i] = x[i] - sigma * gc[i];
        }
        so.prox(&buf, sigma, &mut p, sw);
        let mut gd = 0.0;
        for i in 0..n {
            p[i] -= x[i];
            gd += gc[i] * p[i];
        }
        for i in 0..n {
            buf[i] = x[i] + p[i];
        }
        let delta = gd + so.h(&buf) - h_x;
        let fmax = hist.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut lam = 1.0;
        let mut steps = 0;
        let fnew = loop {
            for i in 0..n {
                xn[i] = x[i] + lam * p[i];
            }
            let fv = value(&xn, Some(&mut gn), sw);
            evaluations += 1;
            if fv <= fmax + GAMMA * lam * delta {
                break fv;
            }
            steps += 1;
            if steps >= MAX_BACKTRACK || delta.is_nan() || delta >= 0.0 {
                return done!(SpgStatus::LineSearch);
            }
            let lt = -0.5 * lam * lam * delta / (fv - f - lam * delta);
            lam = if lt >= SIGMA1 && lt <= SIGMA2 * lam {
                lt
            } else {
                lam / 2.0
            };
        };
        so.center(&gn, &mut gnc);
        let (mut sts, mut sty) = (0.0, 0.0);
        for i in 0..n {
            let (s, y) = (xn[i] - x[i], gnc[i] - gc[i]);
            sts += s * s;
            sty += s * y;
        }
        sigma = if sty <= 0.0 {
            STEP_MAX
        } else {
            (sts / sty).clamp(STEP_MIN, STEP_MAX)
        };
        std::mem::swap(&mut x, &mut xn);
        std::mem::swap(&mut g, &mut gn);
        std::mem::swap(&mut gc, &mut gnc);
        f = fnew;
        h_x = so.h(&x);
        it += 1;
        hist[it % MEMORY] = f;
    }
}
