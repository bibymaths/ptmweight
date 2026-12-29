//! The fit-versus-variation front by continuation (spec §6, steps 1–5): the static solution tiled over t (λ = ∞),
//! then the λ grid with warm starts and perturbed starts, gap fill by an augmented Lagrangian on the ε-constraint,
//! and the SLSQP polish with its multiplier self-check.
//!
//! The ε-constraints are over the variation components: with `weight_time_vary = "alpha"` (β shared, F_β = 0) the
//! one component F_var = F_α + F_β, λ_β = 0 recorded, and a 1-D grid; with `alpha_beta` (spec §6, owner decision
//! R36) the two components F_α and F_β, multipliers (λ_α, λ_β), and the 2-D grid λ_α × λ_β.
//!
//! 2-D order (ruling R45): grid point (i, j) has λ_α = gᵢ·F_static, λ_β = gⱼ·F_static (g descending), index i·G + j;
//! points are solved in that order, (i, j) warm-started from (i, j − 1), (i, 0) from (i − 1, 0), (0, 0) from λ = ∞.
//! Gap fill (ruling R46) runs between grid neighbours (i, j)–(i, j + 1) and (i, j)–(i + 1, j); the front lists each
//! grid point, then its fills towards (i, j + 1), then towards (i + 1, j).
use crate::config::{KinoptConfig, TfoptConfig, WeightTimeConfig};
use crate::rng::SplitMix;
use crate::smooth::objective::{SmoothObjective, SmoothValue, SmoothWorkspace, Vary};
use crate::smooth::shift::smooth_solve;
use crate::smooth::spg::{pg_test, SpgStatus, Stop, SPG_MAXITER};
use basin::{
    BoxBounds, ConstraintJacobian, ConstraintSet, ConstraintSolveError, CostFunction, DenseMatrix,
    Executor, Gradient, LinearBlock, NonlinearInequalityValues, Slsqp, State,
};
use std::cell::RefCell;
use std::convert::Infallible;

/// RNG stream of the perturbed starts: (seed, [STREAM_SMOOTH, grid index, start, 0]).
const STREAM_SMOOTH: u64 = 2;
/// Augmented Lagrangian (gap fill): outer iterations, and the stop rule |max(c, −μ/ρ)| ≤ AL_TOL·ε (ruling R33).
pub const AL_MAX_OUTER: usize = 50;
pub const AL_TOL: f64 = 1e-6;
/// The multiplier self-check of a polished point (ACCEPTANCE A9): |μ_SLSQP − λ| ≤ this·λ.
pub const POLISH_MU_REL: f64 = 1e-4;

/// What the front needs besides the smooth objective.
#[derive(Debug, Clone, PartialEq)]
pub struct FrontSettings {
    /// λ grid relative to the static F_fit (walked from the highest down).
    pub lambda_grid: Vec<f64>,
    /// Perturbed starts per grid point, besides the warm start.
    pub starts: usize,
    pub gap: f64,
    pub polish_max_vars: usize,
    /// Perturbation: N(0, jitter_scale)·(upper − lower) per entry, then projected.
    pub jitter_scale: f64,
    pub seed: u64,
    pub max_iter: usize,
    /// SLSQP accuracy and iteration cap of the polish (the preset's static solver settings).
    pub polish_accuracy: f64,
    pub polish_maxiter: u64,
}

impl FrontSettings {
    fn new(wt: &WeightTimeConfig, jitter_scale: f64, seed: u64, acc: f64, maxiter: u64) -> Self {
        FrontSettings {
            lambda_grid: wt.lambda_grid.clone(),
            starts: wt.starts,
            gap: wt.gap,
            polish_max_vars: wt.polish_max_vars,
            jitter_scale,
            seed,
            max_iter: SPG_MAXITER,
            polish_accuracy: acc,
            polish_maxiter: maxiter,
        }
    }

    /// KinOpt: `jitter_scale`, `base_seed`, SLSQP at `SLSQP_FTOL`.
    pub fn kinopt(cfg: &KinoptConfig) -> Self {
        Self::new(
            &cfg.weight_time,
            cfg.jitter_scale,
            cfg.base_seed,
            crate::KINOPT_SLSQP_ACCURACY,
            crate::SLSQP_MAXITER,
        )
    }

    /// TFOpt: `jitter_scale`, `seed`, SLSQP at `tol`, `maxiter`.
    pub fn tfopt(cfg: &TfoptConfig) -> Self {
        Self::new(
            &cfg.weight_time,
            cfg.jitter_scale,
            cfg.seed,
            cfg.tol,
            cfg.maxiter,
        )
    }
}

/// Where a front point comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Path,
    GapFill,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Path => "path",
            Source::GapFill => "gap_fill",
        }
    }
}

/// One SPG run of a front point.
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothStart {
    /// 0: the warm start; 1..: the perturbed starts.
    pub start_id: usize,
    pub theta: Vec<f64>,
    pub value: SmoothValue,
    /// ‖P(Θ − ∇Φ) − Θ‖∞ and its tolerance SPG_PG_TOL·max(1, ‖∇Φ‖∞).
    pub pg: f64,
    pub pg_tol: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub status: SpgStatus,
    /// The projected-gradient test passed.
    pub kkt_passed: bool,
}

/// The augmented Lagrangian of a gap-fill point.
#[derive(Debug, Clone, PartialEq)]
pub struct GapFill {
    /// The ε asked for, per variation component (`SmoothObjective::n_comp`).
    pub eps_target: Vec<f64>,
    pub outer_iterations: usize,
    /// |max(c, −μ/ρ)| ≤ AL_TOL·ε for every component, with the inner SPG converged.
    pub converged: bool,
}

/// The multiplier self-check of one ε-constraint of a polished point.
#[derive(Debug, Clone, PartialEq)]
pub struct Multiplier {
    /// The variation component (0: F_var or F_α; 1: F_β).
    pub component: usize,
    pub eps: f64,
    /// The point's λ of this component.
    pub lambda: f64,
    /// SLSQP's multiplier (basin: L = f + μ c, c ≤ 0, so μ = λ at the SPG point).
    pub mu: f64,
    /// |μ − λ| / λ.
    pub rel_err: f64,
    /// |μ − λ| ≤ POLISH_MU_REL·λ.
    pub passed: bool,
}

/// The SLSQP polish of a front point on min F_fit s.t. F_c ≤ ε_c (spec §6 step 5; the components with ε_c > 0).
#[derive(Debug, Clone, PartialEq)]
pub struct Polish {
    pub theta: Vec<f64>,
    pub value: SmoothValue,
    pub converged: bool,
    pub message: String,
    pub nit: u64,
    pub multipliers: Vec<Multiplier>,
    /// Every multiplier passed.
    pub passed: bool,
}

/// A point of the front.
#[derive(Debug, Clone, PartialEq)]
pub struct FrontPoint {
    pub lambda_alpha: f64,
    pub lambda_beta: f64,
    /// ε of the ε-constraint problem the point solves: F_α and F_β at the point.
    pub eps_alpha: f64,
    pub eps_beta: f64,
    pub fit: f64,
    pub f_alpha: f64,
    pub f_beta: f64,
    pub kkt_passed: bool,
    pub source: Source,
    /// The grid position (i, j) of a path point ((i, 0) on the 1-D grid); None for λ = ∞ and gap fills.
    pub grid: Option<(usize, usize)>,
    /// The point's Θ (its selected start).
    pub theta: Vec<f64>,
    /// Every start (bands, task 9d); empty for the λ = ∞ point.
    pub starts: Vec<SmoothStart>,
    pub selected_start: Option<usize>,
    pub gap_fill: Option<GapFill>,
    pub polish: Option<Polish>,
}

impl FrontPoint {
    /// F_var = F_α + F_β.
    pub fn eps(&self) -> f64 {
        self.eps_alpha + self.eps_beta
    }

    /// ε per variation component: [F_α + F_β] (vary = alpha) or [F_α, F_β].
    pub fn eps_comp(&self, so: &SmoothObjective) -> Vec<f64> {
        match so.vary() {
            Vary::Alpha => vec![self.eps()],
            Vary::AlphaBeta => vec![self.eps_alpha, self.eps_beta],
        }
    }

    /// λ per variation component: [λ_α] or [λ_α, λ_β].
    pub fn lam_comp(&self, so: &SmoothObjective) -> Vec<f64> {
        match so.vary() {
            Vary::Alpha => vec![self.lambda_alpha],
            Vary::AlphaBeta => vec![self.lambda_alpha, self.lambda_beta],
        }
    }
}

/// The front: the λ = ∞ point, then the path in grid order with the gap fills after the point they follow.
#[derive(Debug, Clone, PartialEq)]
pub struct Front {
    /// F_fit of the static solution tiled (= its static objective, R30); the λ grid is relative to it.
    pub f_static: f64,
    pub points: Vec<FrontPoint>,
}

impl SmoothObjective {
    /// The number of variation components of the ε-constraints: 1 (vary = alpha) or 2 (alpha_beta).
    pub fn n_comp(&self) -> usize {
        match self.vary() {
            Vary::Alpha => 1,
            Vary::AlphaBeta => 2,
        }
    }

    /// (λ_α, λ_β) of Φ from the component multipliers: (μ, 0) or (μ_α, μ_β).
    fn lam_of(&self, mu: &[f64]) -> (f64, f64) {
        match self.vary() {
            Vary::Alpha => (mu[0], 0.0),
            Vary::AlphaBeta => (mu[0], mu[1]),
        }
    }

    /// The multipliers of the components from (λ_α, λ_β).
    fn mu_of(&self, lam: (f64, f64)) -> Vec<f64> {
        match self.vary() {
            Vary::Alpha => vec![lam.0],
            Vary::AlphaBeta => vec![lam.0, lam.1],
        }
    }

    /// F_var = F_α + F_β at x.
    pub fn f_var(&self, x: &[f64]) -> f64 {
        let (a, b) = self.variation(x, (0.0, 0.0), None);
        a + b
    }

    /// The variation components at x: [F_α + F_β] or [F_α, F_β].
    pub fn f_comp(&self, x: &[f64]) -> Vec<f64> {
        let (a, b) = self.variation(x, (0.0, 0.0), None);
        match self.vary() {
            Vary::Alpha => vec![a + b],
            Vary::AlphaBeta => vec![a, b],
        }
    }

    /// The (λ_α, λ_β) that put weight `w` on component c's gradient.
    fn comp_weight(&self, c: usize, w: f64) -> (f64, f64) {
        match (self.vary(), c) {
            (Vary::Alpha, _) => (w, w),
            (_, 0) => (w, 0.0),
            _ => (0.0, w),
        }
    }

    fn start_from(
        &self,
        id: usize,
        res: crate::smooth::spg::SpgResult,
        lam: (f64, f64),
        sw: &mut SmoothWorkspace,
    ) -> SmoothStart {
        let value = self.eval(&res.x, lam, None, sw);
        SmoothStart {
            start_id: id,
            kkt_passed: res.pg <= res.tol,
            value,
            pg: res.pg,
            pg_tol: res.tol,
            iterations: res.iterations,
            evaluations: res.evaluations,
            status: res.status,
            theta: res.x,
        }
    }

    /// The λ-relative stop of points the polish will check (spec §6, R34, R36): the least over the components with
    /// a finite μ_c > 0 of 1e-5·μ_c·‖∇F_c‖∞ at x (1-D: 1e-5·λ·‖∇(F_α + F_β)‖∞).
    pub fn polish_stop(&self, mu: &[f64], x: &[f64]) -> f64 {
        let mut out = f64::INFINITY;
        for (c, &m) in mu.iter().enumerate() {
            if m.is_finite() && m > 0.0 {
                let mut g = vec![0.0; x.len()];
                self.variation(x, self.comp_weight(c, 1.0), Some(&mut g));
                out = out.min(1e-5 * m * g.iter().fold(0.0f64, |a, v| a.max(v.abs())));
            }
        }
        out
    }

    /// The projected-gradient test of Φ_λ at x: (‖P(x − ∇Φ) − x‖∞, its tolerance).
    pub fn kkt(&self, x: &[f64], lam: (f64, f64), sw: &mut SmoothWorkspace) -> (f64, f64) {
        let n = x.len();
        let mut g = vec![0.0; n];
        self.eval(x, lam, Some(&mut g), sw);
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        pg_test(self.domain(), x, &g, &mut a, &mut b, sw)
    }
}

fn perturbed(
    so: &SmoothObjective,
    x: &[f64],
    s: &FrontSettings,
    point: usize,
    start: usize,
) -> Vec<f64> {
    let mut r = SplitMix::new(s.seed, [STREAM_SMOOTH, point as u64, start as u64, 0]);
    let (lo, hi) = (so.lower(), so.upper());
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v + r.normal() * s.jitter_scale * (hi[i] - lo[i])).clamp(lo[i], hi[i]))
        .collect()
}

/// Whether the polish will run at a point of these multipliers (`polish`'s size and λ conditions; ε is checked
/// there).
fn polished(so: &SmoothObjective, mu: &[f64], s: &FrontSettings) -> bool {
    mu.iter().any(|&m| m.is_finite() && m > 0.0) && so.n_vars() <= s.polish_max_vars
}

fn run_starts(
    so: &SmoothObjective,
    x0s: &[Vec<f64>],
    lam: (f64, f64),
    s: &FrontSettings,
) -> Vec<SmoothStart> {
    let mu = so.mu_of(lam);
    let polish = polished(so, &mu, s);
    let stop_at = |x: &[f64]| so.polish_stop(&mu, x);
    let one = |(i, x0): (usize, &Vec<f64>)| {
        let mut sw = so.workspace();
        let r = smooth_solve(
            so,
            x0,
            |x, g, sw| so.eval(x, lam, g, sw).phi,
            s.max_iter,
            polish.then_some(&stop_at as &dyn Fn(&[f64]) -> f64),
            &mut sw,
        );
        so.start_from(i, r, lam, &mut sw)
    };
    #[cfg(feature = "native")]
    {
        use rayon::prelude::*;
        x0s.par_iter().enumerate().map(one).collect()
    }
    #[cfg(not(feature = "native"))]
    {
        x0s.iter().enumerate().map(one).collect()
    }
}

/// The selected start: the lowest Φ among those that passed the projected-gradient test, else the lowest Φ (ties:
/// the lower start id).
fn select(starts: &[SmoothStart]) -> usize {
    let best = |pass: bool| {
        starts
            .iter()
            .filter(|s| !pass || s.kkt_passed)
            .min_by(|a, b| {
                a.value
                    .phi
                    .total_cmp(&b.value.phi)
                    .then(a.start_id.cmp(&b.start_id))
            })
            .map(|s| s.start_id)
    };
    best(true).or_else(|| best(false)).unwrap()
}

fn point(lam: (f64, f64), source: Source, starts: Vec<SmoothStart>, selected: usize) -> FrontPoint {
    let s = &starts[selected];
    FrontPoint {
        lambda_alpha: lam.0,
        lambda_beta: lam.1,
        eps_alpha: s.value.f_alpha,
        eps_beta: s.value.f_beta,
        fit: s.value.fit,
        f_alpha: s.value.f_alpha,
        f_beta: s.value.f_beta,
        kkt_passed: s.kkt_passed,
        source,
        grid: None,
        theta: s.theta.clone(),
        selected_start: Some(selected),
        starts,
        gap_fill: None,
        polish: None,
    }
}

/// Spec §6 steps 1–4 from the static solution θ (our static layout); `static_kkt` is its KKT verdict, which the
/// λ = ∞ point carries.
pub fn front(
    so: &SmoothObjective,
    theta_static: &[f64],
    static_kkt: bool,
    s: &FrontSettings,
) -> Front {
    let mut sw = so.workspace();
    let x_inf = so.tile(theta_static);
    let v_inf = so.eval(&x_inf, (0.0, 0.0), None, &mut sw);
    let f_static = v_inf.fit;
    let mut points = vec![FrontPoint {
        lambda_alpha: f64::INFINITY,
        lambda_beta: match so.vary() {
            Vary::Alpha => 0.0,
            Vary::AlphaBeta => f64::INFINITY,
        },
        eps_alpha: v_inf.f_alpha,
        eps_beta: v_inf.f_beta,
        fit: v_inf.fit,
        f_alpha: v_inf.f_alpha,
        f_beta: v_inf.f_beta,
        kkt_passed: static_kkt,
        source: Source::Path,
        grid: None,
        theta: x_inf,
        starts: Vec::new(),
        selected_start: None,
        gap_fill: None,
        polish: None,
    }];
    let mut grid = s.lambda_grid.clone();
    grid.sort_by(|a, b| b.total_cmp(a));
    let g_n = grid.len();
    // the grid points (i, j) in solve order: 1-D (i, 0); 2-D row-major
    let cells: Vec<(usize, usize)> = match so.vary() {
        Vary::Alpha => (0..g_n).map(|i| (i, 0)).collect(),
        Vary::AlphaBeta => (0..g_n).flat_map(|i| (0..g_n).map(move |j| (i, j))).collect(),
    };
    let lam_at = |(i, j): (usize, usize)| match so.vary() {
        Vary::Alpha => (grid[i] * f_static, 0.0),
        Vary::AlphaBeta => (grid[i] * f_static, grid[j] * f_static),
    };
    let mut path: Vec<FrontPoint> = Vec::new();
    let pos = |(i, j): (usize, usize)| match so.vary() {
        Vary::Alpha => i,
        Vary::AlphaBeta => i * g_n + j,
    };
    for (k, &(i, j)) in cells.iter().enumerate() {
        let lam = lam_at((i, j));
        let warm = match (i, j) {
            (0, 0) => &points[0],
            (_, 0) => &path[pos((i - 1, 0))],
            _ => &path[pos((i, j - 1))],
        }
        .theta
        .clone();
        let x0s: Vec<Vec<f64>> = std::iter::once(warm.clone())
            .chain((1..=s.starts).map(|r| perturbed(so, &warm, s, k, r)))
            .collect();
        let starts = run_starts(so, &x0s, lam, s);
        let sel = select(&starts);
        let mut p = point(lam, Source::Path, starts, sel);
        p.grid = Some((i, j));
        path.push(p);
    }
    // step 4: gap fill between grid neighbours
    for &(i, j) in &cells {
        let here = &path[pos((i, j))];
        points.push(here.clone());
        let next: Vec<(usize, usize)> = match so.vary() {
            Vary::Alpha => vec![(i + 1, 0)],
            Vary::AlphaBeta => vec![(i, j + 1), (i + 1, j)],
        };
        for (a, b) in next {
            if a < g_n && b < g_n {
                points.extend(gap_fill(so, here, &path[pos((a, b))], s));
            }
        }
    }
    Front { f_static, points }
}

/// ε-constraint solves between two grid neighbours (spec §6 step 4, ruling R46). A component jumps when both ε are
/// positive and differ by more than the factor `gap`; with no jump, nothing. From the start point s (the one with the
/// lower ε of the first jumping component) towards the other t: n = ⌈max_c ln(ratio_c)/ln gap⌉ − 1 (at least 1)
/// points at f = k/(n + 1), ε_c = ε_c(s)·(ε_c(t)/ε_c(s))^f where both are positive, else linearly interpolated;
/// μ₀_c log-interpolated between the λ_c of s and t; each by the augmented Lagrangian, warm-started from the previous
/// solution. Listed from a towards b.
fn gap_fill(
    so: &SmoothObjective,
    a: &FrontPoint,
    b: &FrontPoint,
    s: &FrontSettings,
) -> Vec<FrontPoint> {
    let (ea, eb) = (a.eps_comp(so), b.eps_comp(so));
    let jumps: Vec<usize> = (0..ea.len())
        .filter(|&c| {
            let (lo, hi) = (ea[c].min(eb[c]), ea[c].max(eb[c]));
            lo > 0.0 && hi / lo > s.gap
        })
        .collect();
    let Some(&c0) = jumps.first() else {
        return Vec::new();
    };
    let (lo, hi) = if ea[c0] <= eb[c0] { (a, b) } else { (b, a) };
    let (e_lo, e_hi) = (lo.eps_comp(so), hi.eps_comp(so));
    let (l_lo, l_hi) = (lo.lam_comp(so), hi.lam_comp(so));
    let n_fill = jumps
        .iter()
        .map(|&c| {
            let ratio = e_hi[c].max(e_lo[c]) / e_hi[c].min(e_lo[c]);
            ((ratio.ln() / s.gap.ln()).ceil() as usize).saturating_sub(1)
        })
        .max()
        .unwrap()
        .max(1);
    let mut out = Vec::new();
    let mut x = lo.theta.clone();
    let mut sw = so.workspace();
    for k in 1..=n_fill {
        let f = k as f64 / (n_fill + 1) as f64;
        let eps: Vec<f64> = (0..e_lo.len())
            .map(|c| {
                if e_lo[c] > 0.0 && e_hi[c] > 0.0 {
                    e_lo[c] * (e_hi[c] / e_lo[c]).powf(f)
                } else {
                    e_lo[c] + f * (e_hi[c] - e_lo[c])
                }
            })
            .collect();
        // μ₀ interpolated in log λ between the neighbours
        let mu0: Vec<f64> = (0..e_lo.len())
            .map(|c| (l_lo[c].ln() + f * (l_hi[c].ln() - l_lo[c].ln())).exp())
            .collect();
        let (st, gf, mu) = augmented_lagrangian(so, &x, &eps, &mu0, s, &mut sw);
        x = st.theta.clone();
        let lam = so.lam_of(&mu);
        let mut p = point(lam, Source::GapFill, vec![st], 0);
        p.gap_fill = Some(gf);
        out.push(p);
    }
    // in grid order: from a towards b
    if !std::ptr::eq(lo, a) {
        out.reverse();
    }
    out
}

/// min F_fit s.t. F_c ≤ ε_c: L(x) = F_fit + Σ_c (max(0, μ_c + ρ_c c_c)² − μ_c²)/(2ρ_c), c_c = F_c − ε_c, solved by the
/// smooth solve; μ_c ← max(0, μ_c + ρ_c c_c), ρ_c ×10 when its violation did not fall by a factor 4; stop when every
/// |max(c_c, −μ_c/ρ_c)| ≤ AL_TOL·ε_c. ρ₀ = 0.1·μ₀/ε keeps the constraint active at the warm start. A component with
/// ε_c = 0 is not constrained: its λ stays μ₀ (a fixed penalty). The point's λ is the last μ, for which the inner
/// stationarity is that of Φ_λ; its KKT verdict is the projected-gradient test of Φ_λ. An inner run that does not
/// converge ends the loop (reported).
fn augmented_lagrangian(
    so: &SmoothObjective,
    x0: &[f64],
    eps: &[f64],
    mu0: &[f64],
    s: &FrontSettings,
    sw: &mut SmoothWorkspace,
) -> (SmoothStart, GapFill, Vec<f64>) {
    let k = eps.len();
    let active: Vec<bool> = eps.iter().map(|&e| e > 0.0).collect();
    let mut mu: Vec<f64> = mu0.iter().map(|m| m.max(0.0)).collect();
    let mut rho: Vec<f64> = (0..k)
        .map(|c| {
            if mu[c] > 0.0 {
                0.1 * mu[c] / eps[c]
            } else {
                1.0 / eps[c]
            }
        })
        .collect();
    let mut x = x0.to_vec();
    let mut v_prev = vec![f64::INFINITY; k];
    let mut converged = false;
    let mut outer = 0;
    let mut last = None;
    while outer < AL_MAX_OUTER {
        outer += 1;
        let (m, r) = (mu.clone(), rho.clone());
        // the λ-relative stop with the multiplier estimates of this inner run
        let stop = |x: &[f64]| so.polish_stop(&m, x);
        let stop: Stop = polished(so, &m, s).then_some(&stop);
        let res = smooth_solve(
            so,
            &x,
            |x, g, sw| {
                let fc = so.f_comp(x);
                let mut w = m.clone();
                for c in 0..k {
                    if active[c] {
                        w[c] = (m[c] + r[c] * (fc[c] - eps[c])).max(0.0);
                    }
                }
                let v = so.eval(x, so.lam_of(&w), g, sw);
                let mut l = v.fit;
                for c in 0..k {
                    if active[c] {
                        l += (w[c] * w[c] - m[c] * m[c]) / (2.0 * r[c]);
                    }
                }
                l
            },
            s.max_iter,
            stop,
            sw,
        );
        x = res.x.clone();
        let fc = so.f_comp(&x);
        let mut done = true;
        let mut v = vec![0.0; k];
        for c in 0..k {
            if active[c] {
                let cc = fc[c] - eps[c];
                mu[c] = (m[c] + r[c] * cc).max(0.0);
                v[c] = cc.max(-m[c] / r[c]).abs();
                done &= v[c] <= AL_TOL * eps[c];
            }
        }
        let inner_ok = res.status == SpgStatus::Converged;
        last = Some(res);
        if !inner_ok || done {
            converged = inner_ok;
            break;
        }
        for c in 0..k {
            if active[c] && v[c] > 0.25 * v_prev[c] {
                rho[c] *= 10.0;
            }
        }
        v_prev = v;
    }
    let res = last.unwrap();
    let lam = so.lam_of(&mu);
    let (pg, tol) = so.kkt(&x, lam, sw);
    let mut st = so.start_from(0, res, lam, sw);
    (st.pg, st.pg_tol, st.kkt_passed) = (pg, tol, pg <= tol);
    let gf = GapFill {
        eps_target: eps.to_vec(),
        outer_iterations: outer,
        converged,
    };
    (st, gf, mu)
}

/// The ε-constraint problem for basin's SLSQP, scaled to O(1) (SLSQP's accuracy is absolute): min F_fit/F₀ (full
/// gradient, L1 term included) s.t. (F_c − ε_c)/ε_c ≤ 0 for the components `comps`, F₀ = F_fit at the start. Its
/// multipliers μ′_c give μ_c = μ′_c·F₀/ε_c.
struct EpsProblem<'a> {
    so: &'a SmoothObjective,
    comps: Vec<usize>,
    eps: Vec<f64>,
    f0: f64,
    sw: RefCell<SmoothWorkspace>,
}

impl CostFunction for EpsProblem<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(self
            .so
            .eval(x, (0.0, 0.0), None, &mut self.sw.borrow_mut())
            .fit
            / self.f0)
    }
}

impl Gradient for EpsProblem<'_> {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(self.cost_and_gradient(x)?.1)
    }
    fn cost_and_gradient(&self, x: &Vec<f64>) -> Result<(f64, Vec<f64>), Infallible> {
        let mut g = vec![0.0; x.len()];
        let f = self
            .so
            .eval(x, (0.0, 0.0), Some(&mut g), &mut self.sw.borrow_mut())
            .fit;
        for (gi, (&c, &xi)) in g.iter_mut().zip(self.so.l1_weights().iter().zip(x)) {
            *gi = (*gi + c * if xi >= 0.0 { 1.0 } else { -1.0 }) / self.f0;
        }
        Ok((f / self.f0, g))
    }
}

impl NonlinearInequalityValues for EpsProblem<'_> {
    type Param = Vec<f64>;
    type Values = Vec<f64>;
    type Error = Infallible;
    fn nonlinear_inequalities(
        &self,
        x: &Vec<f64>,
    ) -> Result<Vec<f64>, ConstraintSolveError<Infallible>> {
        let fc = self.so.f_comp(x);
        Ok(self
            .comps
            .iter()
            .zip(&self.eps)
            .map(|(&c, &e)| (fc[c] - e) / e)
            .collect())
    }
}

impl ConstraintJacobian for EpsProblem<'_> {
    type Param = Vec<f64>;
    type Jacobian = DenseMatrix<f64>;
    type Error = Infallible;
    fn constraint_jacobian(
        &self,
        x: &Vec<f64>,
    ) -> Result<DenseMatrix<f64>, ConstraintSolveError<Infallible>> {
        let n = x.len();
        let mut rows = vec![0.0; self.comps.len() * n];
        for (k, (&c, &e)) in self.comps.iter().zip(&self.eps).enumerate() {
            self.so
                .variation(x, self.so.comp_weight(c, 1.0 / e), Some(&mut rows[k * n..(k + 1) * n]));
        }
        Ok(DenseMatrix::from_row_slice(self.comps.len(), n, &rows))
    }
}

/// Spec §6 step 5: polish a front point with basin SLSQP on min F_fit s.t. F_c ≤ ε_c (ε_c = F_c at the point, for
/// the components with ε_c > 0), sum and bound constraints, from the point; compare each SLSQP multiplier with the
/// point's λ_c (A9). `None` for the λ = ∞ point, a point with every ε_c = 0, or more than `polish_max_vars` variables.
pub fn polish(so: &SmoothObjective, p: &FrontPoint, s: &FrontSettings) -> Option<Polish> {
    let n = p.theta.len();
    let fc = so.f_comp(&p.theta);
    let comps: Vec<usize> = (0..fc.len()).filter(|&c| fc[c] > 0.0).collect();
    if !p.lambda_alpha.is_finite() || n > s.polish_max_vars || comps.is_empty() {
        return None;
    }
    let eps: Vec<f64> = comps.iter().map(|&c| fc[c]).collect();
    let f0 = if p.fit > 0.0 { p.fit } else { 1.0 };
    let blocks = so.blocks();
    let mut a = vec![0.0; blocks.len() * n];
    for (row, b) in blocks.iter().enumerate() {
        for &i in &b.idx {
            a[row * n + i] = 1.0;
        }
    }
    let set = ConstraintSet::new()
        .with_bounds(BoxBounds::new(
            Some(so.lower().to_vec()),
            Some(so.upper().to_vec()),
        ))
        .with_linear_equalities(LinearBlock::new(
            DenseMatrix::from_row_slice(blocks.len(), n, &a),
            vec![1.0; blocks.len()],
        ))
        .with_nonlinear_inequalities(comps.len());
    let prob = EpsProblem {
        so,
        comps: comps.clone(),
        eps: eps.clone(),
        f0,
        sw: RefCell::new(so.workspace()),
    };
    let r = Executor::from_start(
        basin::Constrained::new(prob, set),
        Slsqp::new().with_absolute_accuracy_tolerance(s.polish_accuracy),
        p.theta.clone(),
    )
    .max_iter(s.polish_maxiter)
    .run_with_solver()
    .expect("the objective is infallible and the constraints are well formed");
    let theta = r.state.param().clone();
    let converged = r.report.termination.is_converged();
    let raw = r.solver.inequality_multipliers();
    let lam_c = p.lam_comp(so);
    let multipliers: Vec<Multiplier> = comps
        .iter()
        .enumerate()
        .map(|(k, &c)| {
            let mu = raw
                .and_then(|m| m.get(k).copied())
                .map_or(f64::NAN, |m| m * f0 / eps[k]);
            let lam = lam_c[c];
            let rel_err = (mu - lam).abs() / lam;
            Multiplier {
                component: c,
                eps: eps[k],
                lambda: lam,
                mu,
                rel_err,
                passed: rel_err <= POLISH_MU_REL,
            }
        })
        .collect();
    let mut sw = so.workspace();
    let value = so.eval(&theta, (p.lambda_alpha, p.lambda_beta), None, &mut sw);
    Some(Polish {
        value,
        converged,
        message: format!("{:?}", r.report.termination),
        nit: r.report.iteration,
        passed: multipliers.iter().all(|m| m.passed),
        multipliers,
        theta,
    })
}
