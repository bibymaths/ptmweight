//! Static solve (spec §4): feasible geometry, the starts of each preset, basin SLSQP per start, the KKT verdict,
//! acceptance and selection. Ported from `kinopt/local/opt/optrun.py` and `tfopt/local/opt/optrun.py`,
//! `tfopt/local/opt/slsqp.py`, `tfopt/local/optcon/feasibility.py`.
pub mod kkt;

use crate::config::InitStrategy;
use crate::objective::{Objective, Workspace};
use crate::problem::Layer;
use crate::progress::{emit, Progress, ProgressEvent, Stage};
use crate::rng::SplitMix;
use crate::warning::{py_g, Warning};
use basin::{
    BoxBounds, Constrained, ConstraintSet, CostFunction, DenseMatrix, Executor, Gradient,
    LinearBlock, Slsqp, SlsqpFailure, State,
};
use kkt::{kkt_scaled, KktReport, Multipliers};
use std::cell::RefCell;
use std::convert::Infallible;

/// KinOpt `CONSTRAINT_TOL`: a start is feasible when its constraint violation is at most this.
pub const KINOPT_CONSTRAINT_TOL: f64 = 1e-8;
/// KinOpt `ACCEPT_RESIDUAL`.
pub const KINOPT_ACCEPT_RESIDUAL: f64 = 1e-10;

/// The sum groups and bounds of θ. Every parameter is in exactly one group: per target its α (and b), per
/// regulator with several components its β. α, b ∈ [0, 1]; β ∈ [lower_bound, upper_bound].
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    /// The sum-to-one groups: (parameter indices, sum).
    pub groups: Vec<(Vec<usize>, f64)>,
    /// The lower bound of each parameter.
    pub lower: Vec<f64>,
    /// The upper bound of each parameter.
    pub upper: Vec<f64>,
    fixed: Vec<f64>,
    free_groups: Vec<(Vec<usize>, f64)>,
}

impl Geometry {
    /// The groups and bounds of a layer's θ, with β in [beta_lower, beta_upper].
    pub fn new(layer: &Layer, beta_lower: f64, beta_upper: f64) -> Geometry {
        let n_edges = layer.edge_reg.len();
        let (na, np) = (layer.n_alpha(), layer.n_params());
        let mut groups = Vec::new();
        for k in 0..layer.n_targets() {
            let mut idx: Vec<usize> = (layer.edge_ptr[k]..layer.edge_ptr[k + 1]).collect();
            if layer.baseline_share {
                idx.push(n_edges + k);
            }
            groups.push((idx, 1.0));
        }
        for j in 0..layer.regulators.len() {
            let (b0, b1) = (layer.beta_ptr[j], layer.beta_ptr[j + 1]);
            if b1 > b0 {
                groups.push(((b0..b1).collect(), 1.0));
            }
        }
        let mut lower = vec![0.0; np];
        let mut upper = vec![1.0; np];
        lower[na..].fill(beta_lower);
        upper[na..].fill(beta_upper);
        let mut fixed = vec![0.0; np];
        let mut free_groups = Vec::new();
        for (idx, target) in &groups {
            let mut remaining = *target;
            let mut free = Vec::new();
            for &i in idx {
                if lower[i] == upper[i] {
                    fixed[i] = lower[i];
                    remaining -= lower[i];
                } else if lower[i] < upper[i] {
                    free.push(i);
                }
            }
            if !free.is_empty() {
                free_groups.push((free, remaining));
            }
        }
        Geometry {
            groups,
            lower,
            upper,
            fixed,
            free_groups,
        }
    }

    /// TFOpt's `ParameterGeometry` check: every group can reach its sum within the bounds.
    pub fn check_sums(&self) -> Result<(), String> {
        for (idx, target) in &self.groups {
            let lo: f64 = idx.iter().map(|&i| self.lower[i]).sum();
            let hi: f64 = idx.iter().map(|&i| self.upper[i]).sum();
            if idx.iter().any(|&i| self.lower[i] > self.upper[i])
                || lo > target + 1e-12
                || hi < target - 1e-12
            {
                return Err("Infeasible group sum under configured bounds".into());
            }
        }
        Ok(())
    }

    /// Length of the box that `decode` maps onto the feasible set.
    pub fn dimension(&self) -> usize {
        self.free_groups
            .iter()
            .map(|(i, _)| i.len().saturating_sub(1))
            .sum()
    }

    fn tail_sum(v: &[f64], tail: &[usize]) -> f64 {
        tail.iter().map(|&i| v[i]).sum()
    }

    /// TFOpt's `decode`: sequential bounded stick allocation of z ∈ [0, 1]^dimension.
    pub fn decode(&self, z: &[f64]) -> Vec<f64> {
        let mut x = self.fixed.clone();
        let mut offset = 0;
        for (idx, target) in &self.free_groups {
            let mut remaining = *target;
            for (pos, &i) in idx.iter().enumerate() {
                let tail = &idx[pos + 1..];
                let value = if tail.is_empty() {
                    remaining
                } else {
                    let low = self.lower[i].max(remaining - Self::tail_sum(&self.upper, tail));
                    let high = self.upper[i].min(remaining - Self::tail_sum(&self.lower, tail));
                    let v = low + z[offset].clamp(0.0, 1.0) * (high - low).max(0.0);
                    offset += 1;
                    v
                };
                x[i] = value;
                remaining -= value;
            }
        }
        x
    }

    /// TFOpt's `project`: per group, 80 bisection steps for the shift that meets the sum inside the box.
    pub fn project(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.fixed.clone();
        for (idx, target) in &self.free_groups {
            let v: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
            let low: Vec<f64> = idx.iter().map(|&i| self.lower[i]).collect();
            let high: Vec<f64> = idx.iter().map(|&i| self.upper[i]).collect();
            let mut a = (0..v.len())
                .map(|p| v[p] - high[p])
                .fold(f64::INFINITY, f64::min);
            let mut b = (0..v.len())
                .map(|p| v[p] - low[p])
                .fold(f64::NEG_INFINITY, f64::max);
            for _ in 0..80 {
                let mid = (a + b) / 2.0;
                let mass: f64 = (0..v.len())
                    .map(|p| (v[p] - mid).clamp(low[p], high[p]))
                    .sum();
                if mass > *target {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            let shift = (a + b) / 2.0;
            for (p, &i) in idx.iter().enumerate() {
                out[i] = (v[p] - shift).clamp(low[p], high[p]);
            }
        }
        out
    }

    /// Clip x into the bounds.
    pub fn clip(&self, x: &mut [f64]) {
        for (i, v) in x.iter_mut().enumerate() {
            *v = v.clamp(self.lower[i], self.upper[i]);
        }
    }

    /// TFOpt's `violation`: the largest bound violation or group-sum error (∞ if x is not finite).
    pub fn violation_max(&self, x: &[f64]) -> f64 {
        if x.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        let mut e = 0.0f64;
        for (i, v) in x.iter().enumerate() {
            e = e.max(self.lower[i] - v).max(v - self.upper[i]);
        }
        for (idx, target) in &self.groups {
            e = e.max((idx.iter().map(|&i| x[i]).sum::<f64>() - target).abs());
        }
        e
    }

    /// KinOpt's (`constr_violation`, `maxcv`): Σ squared group residuals + squared bound violations, and the largest
    /// absolute residual or bound violation.
    pub fn residuals(&self, x: &[f64]) -> (f64, f64) {
        let (mut eq2, mut eqm) = (0.0f64, 0.0f64);
        for (idx, target) in &self.groups {
            let r = idx.iter().map(|&i| x[i]).sum::<f64>() - target;
            eq2 += r * r;
            eqm = eqm.max(r.abs());
        }
        let (mut bv2, mut bvm) = (0.0f64, 0.0f64);
        for (i, v) in x.iter().enumerate() {
            let b = (self.lower[i] - v).max(v - self.upper[i]).max(0.0);
            bv2 += b * b;
            bvm = bvm.max(b);
        }
        (eq2 + bv2, eqm.max(bvm))
    }
}

/// Stream keys: the reference vector, then one stream per start.
const STREAM_INITIAL: u64 = 0;
const STREAM_START: u64 = 1;

/// KinOpt's starts: the reference vector (α uniform in [0, 1), β uniform in [lb, ub), from `start_seed`), then per
/// start (`base_seed`, start i) uniform with probability 0.25 (`hybrid`), else additive jitter N(0, jitter)·span,
/// clipped to the bounds. Not projected: SLSQP starts from an infeasible point.
pub fn kinopt_starts(
    g: &Geometry,
    n_starts: usize,
    start_seed: u64,
    base_seed: u64,
    strategy: InitStrategy,
    jitter_scale: f64,
) -> Vec<Vec<f64>> {
    let n = g.lower.len();
    let mut r0 = SplitMix::new(start_seed, [STREAM_INITIAL, 0, 0, 0]);
    let p0: Vec<f64> = (0..n).map(|i| r0.range(g.lower[i], g.upper[i])).collect();
    (0..n_starts)
        .map(|s| {
            let mut r = SplitMix::new(base_seed, [STREAM_START, s as u64, 0, 0]);
            let uniform = match strategy {
                InitStrategy::Uniform => true,
                InitStrategy::Hybrid => r.uniform() < 0.25,
                InitStrategy::Jitter => false,
            };
            let mut x: Vec<f64> = if uniform {
                (0..n).map(|i| r.range(g.lower[i], g.upper[i])).collect()
            } else {
                (0..n)
                    .map(|i| p0[i] + r.normal() * jitter_scale * (g.upper[i] - g.lower[i]))
                    .collect()
            };
            g.clip(&mut x);
            x
        })
        .collect()
}

/// TFOpt's starts: x0 decoded from uniform(0.25, 0.75) (`start_seed`); start 0 is x0, start i (`seed`, i) is uniform
/// with probability `p_random`, else x0 + N(0, jitter)·span; clipped, then projected onto the feasible set.
pub fn tfopt_starts(
    g: &Geometry,
    n_starts: usize,
    start_seed: u64,
    seed: u64,
    p_random: f64,
    jitter_scale: f64,
) -> Vec<Vec<f64>> {
    let n = g.lower.len();
    let mut r0 = SplitMix::new(start_seed, [STREAM_INITIAL, 0, 0, 0]);
    let z: Vec<f64> = (0..g.dimension()).map(|_| r0.range(0.25, 0.75)).collect();
    let x0 = g.decode(&z);
    (0..n_starts)
        .map(|s| {
            let mut x = if s == 0 {
                x0.clone()
            } else {
                let mut r = SplitMix::new(seed, [STREAM_START, s as u64, 0, 0]);
                if r.uniform() < p_random {
                    (0..n).map(|i| r.range(g.lower[i], g.upper[i])).collect()
                } else {
                    (0..n)
                        .map(|i| x0[i] + r.normal() * jitter_scale * (g.upper[i] - g.lower[i]))
                        .collect()
                }
            };
            g.clip(&mut x);
            g.project(&x)
        })
        .collect()
}

/// The preset's solver settings and acceptance rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rule {
    /// SLSQP accuracy `SLSQP_FTOL` (1e-12); accepted = success ∧ maxcv ≤ 1e-10 ∧ KKT (solver multipliers, then
    /// estimated).
    Kinopt {
        /// SLSQP accuracy.
        accuracy: f64,
        /// SLSQP iteration cap.
        maxiter: u64,
    },
    /// SLSQP accuracy `tol`; success = converged ∧ violation ≤ `feasibility_tol`; accepted = success ∧ violation ≤
    /// `acceptance_tol` ∧ KKT (estimated multipliers); the best start is polished once.
    Tfopt {
        /// SLSQP accuracy.
        tol: f64,
        /// SLSQP iteration cap.
        maxiter: u64,
        /// Constraint violation up to which a fit counts as feasible (success).
        feasibility_tol: f64,
        /// Constraint violation up to which a start is accepted.
        acceptance_tol: f64,
    },
}

/// One start's result.
#[derive(Debug, Clone, PartialEq)]
pub struct StartOutcome {
    /// The start's id (its index in start order).
    pub start_id: usize,
    /// The starting point.
    pub x0: Vec<f64>,
    /// The solution.
    pub x: Vec<f64>,
    /// The objective at `x`.
    pub fun: f64,
    /// SLSQP's own termination test passed.
    pub converged: bool,
    /// The preset's `success`.
    pub success: bool,
    /// SLSQP's exit message (SciPy's wording).
    pub message: String,
    /// SLSQP iterations.
    pub nit: u64,
    /// Objective evaluations (SciPy's `nfev`).
    pub nfev: u64,
    /// Wall time of the start in seconds (NaN where the target has no clock, wasm32).
    pub runtime_s: f64,
    /// SLSQP's equality multipliers of its last step, one per group, in basin's sign (∇f + Aᵀλ = 0).
    pub multipliers: Option<Vec<f64>>,
    /// KinOpt: Σ squared residuals; TFOpt: the largest violation.
    pub constr_violation: f64,
    /// The largest absolute residual or bound violation.
    pub max_residual: f64,
    /// The constraint violation is within the preset's feasibility tolerance.
    pub feasible: bool,
    /// The KKT verdict.
    pub kkt: KktReport,
    /// success ∧ residual within the acceptance tolerance ∧ KKT passed.
    pub accepted: bool,
}

/// Which fit a solution selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selected {
    /// A start, by its index in `outcomes`.
    Start(usize),
    /// TFOpt's polish of the best start.
    Polish,
}

/// The multistart's result: every start, TFOpt's polish, and the selection.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Every start, in start order.
    pub outcomes: Vec<StartOutcome>,
    /// TFOpt's polish run from the best start.
    pub polish: Option<StartOutcome>,
    /// The selected fit.
    pub selected: Selected,
    /// Set when no start was accepted.
    pub warning: Option<Warning>,
}

impl Solution {
    /// The selected fit's outcome.
    pub fn selected(&self) -> &StartOutcome {
        match self.selected {
            Selected::Start(i) => &self.outcomes[i],
            Selected::Polish => self.polish.as_ref().unwrap(),
        }
    }
}

struct Fit<'a> {
    obj: &'a Objective,
    ws: RefCell<Workspace>,
}

impl CostFunction for Fit<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(self.obj.value(x, &mut self.ws.borrow_mut()))
    }
}

impl Gradient for Fit<'_> {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(self.cost_and_gradient(x)?.1)
    }
    fn cost_and_gradient(&self, x: &Vec<f64>) -> Result<(f64, Vec<f64>), Infallible> {
        let mut g = vec![0.0; x.len()];
        let f = self.obj.value_grad(x, &mut g, &mut self.ws.borrow_mut());
        Ok((f, g))
    }
}

fn scipy_message(
    converged: bool,
    code: basin::TerminationCode,
    failure: Option<SlsqpFailure>,
) -> String {
    if converged {
        return "Optimization terminated successfully".into();
    }
    if code == basin::TerminationCode::MaxIter {
        return "Iteration limit reached".into();
    }
    match failure {
        Some(SlsqpFailure::TooManyEqualities) => {
            "More equality constraints than independent variables"
        }
        Some(SlsqpFailure::SubproblemIterationLimit) => {
            "More than 3*n iterations in LSQ subproblem"
        }
        Some(SlsqpFailure::IncompatibleConstraints) => "Inequality constraints incompatible",
        Some(SlsqpFailure::SingularSubproblem) => "Singular matrix E in LSQ subproblem",
        Some(SlsqpFailure::RankDeficientEqualities) => {
            "Rank-deficient equality constraint subproblem HFTI"
        }
        Some(SlsqpFailure::NonDescentDirection) | Some(SlsqpFailure::LineSearchFailed) => {
            "Positive directional derivative for linesearch"
        }
        Some(SlsqpFailure::NonFiniteEvaluation) => "Non-finite objective, gradient or model value",
        _ => "Stopped without convergence",
    }
    .into()
}

/// One SLSQP run from `x0`, with the preset's success, violation, KKT and acceptance.
pub fn solve_start(
    obj: &Objective,
    g: &Geometry,
    start_id: usize,
    x0: &[f64],
    rule: &Rule,
) -> StartOutcome {
    let (accuracy, maxiter) = match *rule {
        Rule::Kinopt { accuracy, maxiter } => (accuracy, maxiter),
        Rule::Tfopt { tol, maxiter, .. } => (tol, maxiter),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let clock = std::time::Instant::now();
    let n = x0.len();
    let mut a = vec![0.0; g.groups.len() * n];
    for (row, (idx, _)) in g.groups.iter().enumerate() {
        for &i in idx {
            a[row * n + i] = 1.0;
        }
    }
    let b: Vec<f64> = g.groups.iter().map(|(_, t)| *t).collect();
    let set = ConstraintSet::new()
        .with_bounds(BoxBounds::new(Some(g.lower.clone()), Some(g.upper.clone())))
        .with_linear_equalities(LinearBlock::new(
            DenseMatrix::from_row_slice(g.groups.len(), n, &a),
            b,
        ));
    let fit = Fit {
        obj,
        ws: RefCell::new(obj.workspace()),
    };
    let r = Executor::from_start(
        Constrained::new(fit, set),
        Slsqp::new().with_absolute_accuracy_tolerance(accuracy),
        x0.to_vec(),
    )
    .max_iter(maxiter)
    .run_with_solver()
    .expect("the objective is infallible and the constraints are well formed");
    let x = r.state.param().clone();
    let converged = r.report.termination.is_converged();
    let message = scipy_message(converged, r.report.code(), r.solver.failure());
    let multipliers = r.solver.equality_multipliers().map(|m| m.to_vec());
    let nit = r.report.iteration;
    let nfev = r.counts.cost_evals;

    let mut ws = obj.workspace();
    let mut grad = vec![0.0; n];
    let fun = obj.value_grad(&x, &mut grad, &mut ws);
    let finite = x.iter().all(|v| v.is_finite());
    let gnorm = grad
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(if finite {
            obj.fixed_grad_inf(&x, &mut ws)
        } else {
            0.0
        });
    #[cfg(not(target_arch = "wasm32"))]
    let runtime_s = clock.elapsed().as_secs_f64();
    #[cfg(target_arch = "wasm32")]
    let runtime_s = f64::NAN;
    match *rule {
        Rule::Kinopt { .. } => {
            let (cv, maxcv) = g.residuals(&x);
            let lambda = match &multipliers {
                Some(m) => Multipliers::SolverThenEstimated(m),
                None => Multipliers::Estimated,
            };
            let kkt = kkt_scaled(&grad, &x, &g.groups, &g.lower, &g.upper, lambda, gnorm);
            StartOutcome {
                start_id,
                x0: x0.to_vec(),
                x,
                fun,
                converged,
                success: converged,
                message,
                nit,
                nfev,
                runtime_s,
                multipliers,
                constr_violation: cv,
                max_residual: maxcv,
                feasible: cv <= KINOPT_CONSTRAINT_TOL,
                accepted: converged && maxcv <= KINOPT_ACCEPT_RESIDUAL && kkt.passed,
                kkt,
            }
        }
        Rule::Tfopt {
            feasibility_tol,
            acceptance_tol,
            ..
        } => {
            let v = g.violation_max(&x);
            let feasible = v <= feasibility_tol;
            let success = fun.is_finite() && converged && feasible;
            let kkt = if finite {
                kkt_scaled(
                    &grad,
                    &x,
                    &g.groups,
                    &g.lower,
                    &g.upper,
                    Multipliers::Estimated,
                    gnorm,
                )
            } else {
                KktReport::not_run()
            };
            StartOutcome {
                start_id,
                x0: x0.to_vec(),
                x,
                fun,
                converged,
                success,
                message,
                nit,
                nfev,
                runtime_s,
                multipliers,
                constr_violation: v,
                max_residual: v,
                feasible,
                accepted: success && v.is_finite() && v <= acceptance_tol && kkt.passed,
                kkt,
            }
        }
    }
}

fn run_all(
    obj: &Objective,
    g: &Geometry,
    starts: &[Vec<f64>],
    rule: &Rule,
    progress: Option<Progress>,
) -> Vec<StartOutcome> {
    let total = starts.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let one = |i: usize, x0: &Vec<f64>| {
        let o = solve_start(obj, g, i, x0, rule);
        let done = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        emit(progress, ProgressEvent::Start { done, total });
        o
    };
    #[cfg(feature = "native")]
    {
        use rayon::prelude::*;
        starts
            .par_iter()
            .enumerate()
            .map(|(i, x0)| one(i, x0))
            .collect()
    }
    #[cfg(not(feature = "native"))]
    {
        starts
            .iter()
            .enumerate()
            .map(|(i, x0)| one(i, x0))
            .collect()
    }
}

fn no_accepted(tol: f64) -> Warning {
    Warning::new(
        "no_accepted_start",
        format!(
            "No start passed the acceptance rule (converged, residuals <= {}, KKT conditions passed); \
             selecting by the objective among the feasible starts.",
            py_g(tol)
        ),
    )
}

/// KinOpt's `select_start` (prefer_feasible), with the start id in place of the run time as the last key (R10).
fn kinopt_select(outcomes: &[StartOutcome]) -> usize {
    let accepted = outcomes.iter().filter(|o| o.accepted);
    if let Some(best) =
        accepted.min_by(|a, b| a.fun.total_cmp(&b.fun).then(a.start_id.cmp(&b.start_id)))
    {
        return best.start_id;
    }
    let key = |o: &StartOutcome| {
        let f = o.feasible;
        (
            !f as u8,
            !o.success as u8,
            if f { o.fun } else { o.constr_violation },
            if f { o.constr_violation } else { o.fun },
        )
    };
    outcomes
        .iter()
        .min_by(|a, b| {
            let (ka, kb) = (key(a), key(b));
            ka.0.cmp(&kb.0)
                .then(ka.1.cmp(&kb.1))
                .then(ka.2.total_cmp(&kb.2))
                .then(ka.3.total_cmp(&kb.3))
                .then(a.start_id.cmp(&b.start_id))
        })
        .unwrap()
        .start_id
}

/// TFOpt's `_result_sort_key`, the run time replaced by start order (stable sort; R10).
pub fn tfopt_cmp(a: &StartOutcome, b: &StartOutcome) -> std::cmp::Ordering {
    let key = |o: &StartOutcome| {
        let obj = if o.fun.is_finite() {
            o.fun
        } else {
            f64::INFINITY
        };
        let q = if o.feasible {
            (obj, o.constr_violation)
        } else {
            (o.constr_violation, obj)
        };
        (
            (!o.accepted) as u8,
            (!o.feasible) as u8,
            (!o.success) as u8,
            q,
        )
    };
    let (ka, kb) = (key(a), key(b));
    (ka.0, ka.1, ka.2)
        .cmp(&(kb.0, kb.1, kb.2))
        .then(ka.3 .0.total_cmp(&kb.3 .0))
        .then(ka.3 .1.total_cmp(&kb.3 .1))
}

/// Every start (in parallel with `native`; each start is sequential, so the result does not depend on the thread
/// count), then the preset's selection.
pub fn solve_static(obj: &Objective, g: &Geometry, starts: Vec<Vec<f64>>, rule: &Rule) -> Solution {
    solve_static_progress(obj, g, starts, rule, None)
}

/// `solve_static`, reporting each finished start (and the polish) to `progress`; the result is the same.
pub fn solve_static_progress(
    obj: &Objective,
    g: &Geometry,
    starts: Vec<Vec<f64>>,
    rule: &Rule,
    progress: Option<Progress>,
) -> Solution {
    let outcomes = run_all(obj, g, &starts, rule, progress);
    select_static(obj, g, outcomes, rule, progress)
}

/// The preset's selection (and TFOpt's polish) over every start's outcome, in start order (`outcomes[i]` is
/// `solve_start` of start i): the second half of `solve_static`, for front ends that run the starts themselves (the
/// wasm worker pool). The same outcomes give the same `Solution`, wherever they were computed.
pub fn select_static(
    obj: &Objective,
    g: &Geometry,
    outcomes: Vec<StartOutcome>,
    rule: &Rule,
    progress: Option<Progress>,
) -> Solution {
    match *rule {
        Rule::Kinopt { .. } => {
            let i = kinopt_select(&outcomes);
            let warning = (!outcomes[i].accepted).then(|| no_accepted(KINOPT_ACCEPT_RESIDUAL));
            Solution {
                outcomes,
                polish: None,
                selected: Selected::Start(i),
                warning,
            }
        }
        Rule::Tfopt { acceptance_tol, .. } => {
            let mut order: Vec<usize> = (0..outcomes.len()).collect();
            order.sort_by(|&a, &b| tfopt_cmp(&outcomes[a], &outcomes[b]));
            let best = &outcomes[order[0]];
            emit(progress, ProgressEvent::Stage(Stage::Polish));
            let polish = solve_start(obj, g, best.start_id, &best.x, rule);
            // min((best, candidate)): the candidate only if strictly better
            let selected = if tfopt_cmp(&polish, best).is_lt() {
                Selected::Polish
            } else {
                Selected::Start(order[0])
            };
            let accepted = match selected {
                Selected::Polish => polish.accepted,
                Selected::Start(i) => outcomes[i].accepted,
            };
            Solution {
                outcomes,
                polish: Some(polish),
                selected,
                warning: (!accepted).then(|| no_accepted(acceptance_tol)),
            }
        }
    }
}
