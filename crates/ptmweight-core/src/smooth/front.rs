//! The fit-versus-variation front by continuation (spec §6, steps 1–5): the static solution tiled over t (λ = ∞),
//! then the λ grid with warm starts and perturbed starts, gap fill by an augmented Lagrangian on the ε-constraint,
//! and the SLSQP polish with its multiplier self-check.
//!
//! The variation of a point is F_var = F_α + F_β; F_β is 0 with `weight_time_vary = "alpha"` (β shared), where
//! λ_β = 0 is recorded. With `alpha_beta` one λ runs both terms: λ_β = λ_α (ruling R32).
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
    /// The ε asked for.
    pub eps_target: f64,
    pub outer_iterations: usize,
    /// |max(c, −μ/ρ)| ≤ AL_TOL·ε with the inner SPG converged.
    pub converged: bool,
}

/// The SLSQP polish of a front point on min F_fit s.t. F_var ≤ ε (spec §6 step 5).
#[derive(Debug, Clone, PartialEq)]
pub struct Polish {
    pub theta: Vec<f64>,
    pub value: SmoothValue,
    pub eps: f64,
    pub converged: bool,
    pub message: String,
    pub nit: u64,
    /// SLSQP's multiplier of F_var ≤ ε (basin: L = f + μ c, c ≤ 0, so μ = λ at the SPG point).
    pub mu: f64,
    /// |μ − λ| / λ.
    pub mu_rel_err: f64,
    /// |μ − λ| ≤ POLISH_MU_REL·λ.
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
}

/// The front: the λ = ∞ point, then the path in grid order with the gap fills after the point they follow.
#[derive(Debug, Clone, PartialEq)]
pub struct Front {
    /// F_fit of the static solution tiled (= its static objective, R30); the λ grid is relative to it.
    pub f_static: f64,
    pub points: Vec<FrontPoint>,
}

impl SmoothObjective {
    /// λ_β for a λ_α (R32).
    fn lam(&self, lam: f64) -> (f64, f64) {
        match self.vary() {
            Vary::Alpha => (lam, 0.0),
            Vary::AlphaBeta => (lam, lam),
        }
    }

    /// F_var = F_α + F_β at x.
    pub fn f_var(&self, x: &[f64]) -> f64 {
        let (a, b) = self.variation(x, (0.0, 0.0), None);
        a + b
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

    /// The λ-relative stop of points the polish will check (spec §6, R34): 1e-5·λ·‖∇(F_α + F_β)‖∞ at x.
    pub fn polish_stop(&self, lam: f64, x: &[f64]) -> f64 {
        let mut g = vec![0.0; x.len()];
        self.variation(x, (1.0, 1.0), Some(&mut g));
        1e-5 * lam * g.iter().fold(0.0f64, |a, v| a.max(v.abs()))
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

/// Whether the polish will run at a point of this λ (`polish`'s size and λ conditions; ε is checked there).
fn polished(so: &SmoothObjective, lam: f64, s: &FrontSettings) -> bool {
    lam.is_finite() && lam > 0.0 && so.n_vars() <= s.polish_max_vars
}

fn run_starts(
    so: &SmoothObjective,
    x0s: &[Vec<f64>],
    lam: (f64, f64),
    s: &FrontSettings,
) -> Vec<SmoothStart> {
    let polish = polished(so, lam.0, s);
    let stop_at = |x: &[f64]| so.polish_stop(lam.0, x);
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
        theta: x_inf,
        starts: Vec::new(),
        selected_start: None,
        gap_fill: None,
        polish: None,
    }];
    let mut grid = s.lambda_grid.clone();
    grid.sort_by(|a, b| b.total_cmp(a));
    let mut path: Vec<FrontPoint> = Vec::new();
    for (i, g) in grid.iter().enumerate() {
        let lam = so.lam(g * f_static);
        let warm = path.last().map_or(&points[0], |p| p).theta.clone();
        let x0s: Vec<Vec<f64>> = std::iter::once(warm.clone())
            .chain((1..=s.starts).map(|k| perturbed(so, &warm, s, i, k)))
            .collect();
        let starts = run_starts(so, &x0s, lam, s);
        let sel = select(&starts);
        path.push(point(lam, Source::Path, starts, sel));
    }
    // step 4: gap fill between consecutive path points
    for w in 0..path.len() {
        points.push(path[w].clone());
        if let Some(next) = path.get(w + 1) {
            points.extend(gap_fill(so, &path[w], next, s));
        }
    }
    Front { f_static, points }
}

/// ε-constraint solves between two path points whose ε differ by more than the factor `gap`: ε on a geometric grid
/// of ratio ≤ gap, each by an augmented Lagrangian with SPG inside, warm-started from the previous solution.
fn gap_fill(
    so: &SmoothObjective,
    a: &FrontPoint,
    b: &FrontPoint,
    s: &FrontSettings,
) -> Vec<FrontPoint> {
    let (lo, hi) = if a.eps() <= b.eps() { (a, b) } else { (b, a) };
    let (e_lo, e_hi) = (lo.eps(), hi.eps());
    if !(e_lo > 0.0 && e_hi / e_lo > s.gap) {
        return Vec::new();
    }
    let ratio = e_hi / e_lo;
    let n_fill = ((ratio.ln() / s.gap.ln()).ceil() as usize)
        .saturating_sub(1)
        .max(1);
    let mut out = Vec::new();
    let mut x = lo.theta.clone();
    let mut sw = so.workspace();
    for k in 1..=n_fill {
        let f = k as f64 / (n_fill + 1) as f64;
        let eps = e_lo * ratio.powf(f);
        // μ₀ interpolated in log λ between the neighbours (the lower-ε point has the larger λ)
        let mu0 = (lo.lambda_alpha.ln() + f * (hi.lambda_alpha.ln() - lo.lambda_alpha.ln())).exp();
        let (st, gf) = augmented_lagrangian(so, &x, eps, mu0, s, &mut sw);
        x = st.theta.clone();
        let lam = so.lam(gf.1);
        let mut p = point(lam, Source::GapFill, vec![st], 0);
        p.gap_fill = Some(gf.0);
        out.push(p);
    }
    // in path order: from a towards b
    if a.eps() > b.eps() {
        out.reverse();
    }
    out
}

/// min F_fit s.t. F_var ≤ ε: L(x) = F_fit + (max(0, μ + ρc)² − μ²)/(2ρ), c = F_var − ε, SPG on L; μ ← max(0, μ + ρc),
/// ρ ×10 when the violation did not fall by a factor 4. ρ₀ = 0.1·μ₀/ε keeps the constraint active at the warm start
/// (whose F_var is below ε). The point's λ is the last μ, for which the inner SPG's stationarity is that of Φ_λ; its
/// KKT verdict is the projected-gradient test of Φ_λ. An inner run that does not converge ends the loop (reported).
fn augmented_lagrangian(
    so: &SmoothObjective,
    x0: &[f64],
    eps: f64,
    mu0: f64,
    s: &FrontSettings,
    sw: &mut SmoothWorkspace,
) -> (SmoothStart, (GapFill, f64)) {
    let mu0 = mu0.max(0.0);
    let (mut mu, mut rho) = (
        mu0,
        if mu0 > 0.0 {
            0.1 * mu0 / eps
        } else {
            1.0 / eps
        },
    );
    let mut x = x0.to_vec();
    let mut v_prev = f64::INFINITY;
    let mut converged = false;
    let mut outer = 0;
    let mut last = None;
    while outer < AL_MAX_OUTER {
        outer += 1;
        let (m, r) = (mu, rho);
        // the λ-relative stop with the multiplier estimate of this inner run
        let stop = |x: &[f64]| so.polish_stop(m, x);
        let stop: Stop = polished(so, m, s).then_some(&stop);
        let res = smooth_solve(
            so,
            &x,
            |x, g, sw| {
                let c = so.f_var(x) - eps;
                let w = (m + r * c).max(0.0);
                let v = so.eval(x, so.lam(w), g, sw);
                v.fit + (w * w - m * m) / (2.0 * r)
            },
            s.max_iter,
            stop,
            sw,
        );
        x = res.x.clone();
        let c = so.f_var(&x) - eps;
        mu = (m + r * c).max(0.0);
        let v = c.max(-m / r).abs();
        let inner_ok = res.status == SpgStatus::Converged;
        last = Some(res);
        if !inner_ok || v <= AL_TOL * eps {
            converged = inner_ok;
            break;
        }
        if v > 0.25 * v_prev {
            rho *= 10.0;
        }
        v_prev = v;
    }
    let res = last.unwrap();
    let lam = so.lam(mu);
    let (pg, tol) = so.kkt(&x, lam, sw);
    let mut st = so.start_from(0, res, lam, sw);
    (st.pg, st.pg_tol, st.kkt_passed) = (pg, tol, pg <= tol);
    let gf = GapFill {
        eps_target: eps,
        outer_iterations: outer,
        converged,
    };
    (st, (gf, mu))
}

/// The ε-constraint problem for basin's SLSQP, scaled to O(1) (SLSQP's accuracy is absolute): min F_fit/F₀ (full
/// gradient, L1 term included) s.t. (F_var − ε)/ε ≤ 0, F₀ = F_fit at the start. Its multiplier μ′ is μ = μ′·F₀/ε.
struct EpsProblem<'a> {
    so: &'a SmoothObjective,
    eps: f64,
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
        Ok(vec![(self.so.f_var(x) - self.eps) / self.eps])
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
        let mut g = vec![0.0; x.len()];
        self.so
            .variation(x, (1.0 / self.eps, 1.0 / self.eps), Some(&mut g));
        Ok(DenseMatrix::from_row_slice(1, x.len(), &g))
    }
}

/// Spec §6 step 5: polish a front point with basin SLSQP on min F_fit s.t. F_var ≤ ε (ε = F_var at the point), sum
/// and bound constraints, from the point; compare SLSQP's multiplier with the point's λ. `None` for the λ = ∞ point
/// or a point with F_var = 0, or with more than `polish_max_vars` variables.
pub fn polish(so: &SmoothObjective, p: &FrontPoint, s: &FrontSettings) -> Option<Polish> {
    let n = p.theta.len();
    let eps = so.f_var(&p.theta);
    if !p.lambda_alpha.is_finite() || n > s.polish_max_vars || eps.is_nan() || eps <= 0.0 {
        return None;
    }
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
        .with_nonlinear_inequalities(1);
    let prob = EpsProblem {
        so,
        eps,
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
    let mu = r
        .solver
        .inequality_multipliers()
        .and_then(|m| m.first().copied())
        .map_or(f64::NAN, |m| m * f0 / eps);
    let lam = p.lambda_alpha;
    let mu_rel_err = (mu - lam).abs() / lam;
    let mut sw = so.workspace();
    let value = so.eval(&theta, so.lam(lam), None, &mut sw);
    Some(Polish {
        value,
        eps,
        converged,
        message: format!("{:?}", r.report.termination),
        nit: r.report.iteration,
        mu,
        mu_rel_err,
        passed: mu_rel_err <= POLISH_MU_REL,
        theta,
    })
}
