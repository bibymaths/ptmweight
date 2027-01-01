//! KKT verdict at a point, ported from `kinopt/optimality/kkt_diagnostics.py` and
//! `tfopt/optimality/kkt_diagnostics.py` (same tolerances and residuals).
//!
//! min f(x) s.t. Σ_{i∈G} xᵢ = t_G for disjoint groups G, l ≤ x ≤ u. Stationarity ∇f + Aᵀλ − μ_l + μ_u = 0 with
//! μ ≥ 0 on the active bounds (x − l ≤ 1e-10, u − x ≤ 1e-10). λ is the solver's (basin's sign, ∇f + Aᵀλ = 0, which
//! is −SciPy's `result.multipliers`) or estimated. The groups are disjoint, so the estimate separates into one
//! convex, piecewise-quadratic problem in λ per group, solved by bisection as TFOpt does; KinOpt solves the same
//! least-squares problem with BVLS (the minimiser is the same; ruling R9).

/// `DEFAULT_TOLERANCES` of both tools; stationarity is relative to max(1, ‖∇f‖∞).
pub const STATIONARITY_TOL: f64 = 1e-5;
/// Primal feasibility tolerance (equality residuals and bound violations).
pub const PRIMAL_TOL: f64 = 1e-10;
/// Dual feasibility tolerance (μ ≥ −tol).
pub const DUAL_TOL: f64 = 1e-10;
/// Complementary slackness tolerance.
pub const COMPLEMENTARY_TOL: f64 = 1e-8;
/// A bound is active when x is within this of it.
pub const ACTIVE_TOL: f64 = 1e-10;

/// Where λ comes from.
#[derive(Debug, Clone, Copy)]
pub enum Multipliers<'a> {
    /// Estimated (TFOpt; KinOpt without solver multipliers).
    Estimated,
    /// The solver's, in basin's sign.
    Solver(&'a [f64]),
    /// KinOpt's `kkt_verdict`: the solver's; if they fail, estimated ones; the estimated report if it passes.
    SolverThenEstimated(&'a [f64]),
}

/// The KKT residuals at a point and the verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KktReport {
    /// The stationarity residual, relative to max(1, ‖∇f‖∞).
    pub stationarity: f64,
    /// The largest equality residual or bound violation.
    pub primal: f64,
    /// The largest violation of μ ≥ 0: the maximum of −μ over the bound multipliers (0 when every μ ≥ 0).
    pub dual: f64,
    /// The largest |μ · (distance to its bound)|.
    pub complementary: f64,
    /// Every residual is within its tolerance.
    pub passed: bool,
    /// λ came from the solver.
    pub solver: bool,
}

impl KktReport {
    /// A report for a point whose KKT check did not run: NaN residuals, not passed.
    pub fn not_run() -> Self {
        KktReport {
            stationarity: f64::NAN,
            primal: f64::NAN,
            dual: f64::NAN,
            complementary: f64::NAN,
            passed: false,
            solver: false,
        }
    }
}

/// A verdict with the multipliers behind it (KinOpt's and TFOpt's `KKTReport.multipliers`).
#[derive(Debug, Clone, PartialEq)]
pub struct KktDetail {
    /// The verdict.
    pub report: KktReport,
    /// One per group, basin's sign (∇f + Aᵀλ − μ_l + μ_u = 0).
    pub lambda: Vec<f64>,
    /// Per parameter; 0 where the bound is not active.
    pub mu_lower: Vec<f64>,
    /// Per parameter; 0 where the bound is not active.
    pub mu_upper: Vec<f64>,
    /// The parameters at their lower bound.
    pub active_lower: Vec<usize>,
    /// The parameters at their upper bound.
    pub active_upper: Vec<usize>,
}

/// `kkt_scaled` with the multipliers it used.
pub fn kkt_detail(
    grad: &[f64],
    x: &[f64],
    groups: &[(Vec<usize>, f64)],
    lower: &[f64],
    upper: &[f64],
    lambda: Multipliers,
    grad_scale: f64,
) -> KktDetail {
    match lambda {
        Multipliers::Estimated => diagnose(grad, x, groups, lower, upper, None, grad_scale),
        Multipliers::Solver(m) => diagnose(grad, x, groups, lower, upper, Some(m), grad_scale),
        Multipliers::SolverThenEstimated(m) => {
            let r = diagnose(grad, x, groups, lower, upper, Some(m), grad_scale);
            if r.report.passed {
                return r;
            }
            let e = diagnose(grad, x, groups, lower, upper, None, grad_scale);
            if e.report.passed {
                e
            } else {
                r
            }
        }
    }
}

/// The verdict at `x` with gradient `grad`. `grad_scale` is ‖∇f‖∞ (it may cover parameters the Python tools carry
/// and we fix; see `Objective::fixed_grad_inf`).
pub fn kkt_scaled(
    grad: &[f64],
    x: &[f64],
    groups: &[(Vec<usize>, f64)],
    lower: &[f64],
    upper: &[f64],
    lambda: Multipliers,
    grad_scale: f64,
) -> KktReport {
    kkt_detail(grad, x, groups, lower, upper, lambda, grad_scale).report
}

/// `kkt_scaled` with ‖∇f‖∞ of `grad` itself.
pub fn kkt(
    grad: &[f64],
    x: &[f64],
    groups: &[(Vec<usize>, f64)],
    lower: &[f64],
    upper: &[f64],
    lambda: Multipliers,
) -> KktReport {
    let gnorm = grad.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    kkt_scaled(grad, x, groups, lower, upper, lambda, gnorm)
}

fn diagnose(
    g: &[f64],
    x: &[f64],
    groups: &[(Vec<usize>, f64)],
    lower: &[f64],
    upper: &[f64],
    solver: Option<&[f64]>,
    gnorm: f64,
) -> KktDetail {
    let n = x.len();
    let at_l: Vec<bool> = (0..n).map(|i| x[i] - lower[i] <= ACTIVE_TOL).collect();
    let at_u: Vec<bool> = (0..n).map(|i| upper[i] - x[i] <= ACTIVE_TOL).collect();
    let mut shift = vec![0.0; n];
    let mut lambda = Vec::with_capacity(groups.len());
    for (row, (idx, _)) in groups.iter().enumerate() {
        let lam = match solver {
            Some(m) => m[row],
            None => group_lambda(g, idx, &at_l, &at_u),
        };
        lambda.push(lam);
        for &i in idx {
            shift[i] = lam;
        }
    }
    let (mut stat, mut dual, mut comp) = (0.0f64, 0.0f64, 0.0f64);
    let (mut mu_lower, mut mu_upper) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let r = g[i] + shift[i];
        let mu_l = if at_l[i] { r.max(0.0) } else { 0.0 };
        let mu_u = if at_u[i] { (-r).max(0.0) } else { 0.0 };
        (mu_lower[i], mu_upper[i]) = (mu_l, mu_u);
        stat = stat.max((r - mu_l + mu_u).abs());
        dual = dual.max(-mu_l).max(-mu_u);
        comp = comp
            .max((mu_l * (x[i] - lower[i])).abs())
            .max((mu_u * (upper[i] - x[i])).abs());
    }
    let stat = if n > 0 { stat / gnorm.max(1.0) } else { 0.0 };
    let mut primal = 0.0f64;
    for (idx, target) in groups {
        let s: f64 = idx.iter().map(|&i| x[i]).sum();
        primal = primal.max((s - target).abs());
    }
    for i in 0..n {
        primal = primal.max(lower[i] - x[i]).max(x[i] - upper[i]);
    }
    let dual = dual + 0.0; // no −0.0
    let report = KktReport {
        stationarity: stat,
        primal,
        dual,
        complementary: comp,
        passed: stat <= STATIONARITY_TOL
            && primal <= PRIMAL_TOL
            && dual <= DUAL_TOL
            && comp <= COMPLEMENTARY_TOL,
        solver: solver.is_some(),
    };
    KktDetail {
        report,
        lambda,
        mu_lower,
        mu_upper,
        active_lower: (0..n).filter(|&i| at_l[i]).collect(),
        active_upper: (0..n).filter(|&i| at_u[i]).collect(),
    }
}

/// TFOpt's `_group_lambda`: λ minimising Σ_free (g+λ)² + Σ_lower min(0, g+λ)² + Σ_upper max(0, g+λ)², by bisection on
/// its monotone derivative (200 steps at most), the midpoint of the zero-slope set.
fn group_lambda(g: &[f64], idx: &[usize], at_l: &[bool], at_u: &[bool]) -> f64 {
    if idx.is_empty() {
        return 0.0;
    }
    let class = |i: usize| match (at_l[i], at_u[i]) {
        (false, false) => 0u8, // free
        (true, false) => 1,    // lower only
        (false, true) => 2,    // upper only
        (true, true) => 3,     // both: either multiplier absorbs it
    };
    let slope = |lam: f64| {
        let mut s = 0.0;
        for &i in idx {
            let r = g[i] + lam;
            s += match class(i) {
                0 => r,
                1 => r.min(0.0),
                2 => r.max(0.0),
                _ => 0.0,
            };
        }
        s
    };
    let lo0 = idx.iter().map(|&i| -g[i]).fold(f64::INFINITY, f64::min) - 1.0;
    let hi0 = idx.iter().map(|&i| -g[i]).fold(f64::NEG_INFINITY, f64::max) + 1.0;
    let any_free = idx.iter().any(|&i| class(i) == 0);
    if !any_free && slope(lo0) == 0.0 && slope(hi0) == 0.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (lo0, hi0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if slope(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo <= 4.0 * f64::EPSILON * mid.abs().max(1.0) {
            break;
        }
    }
    0.5 * (lo + hi)
}
