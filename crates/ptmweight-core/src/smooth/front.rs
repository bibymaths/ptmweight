//! The fit-versus-variation front (spec §6, scale-free rules S1–S6, owner decision R47): the static solution tiled
//! over t (λ = ∞), then the adaptive front in the dimensionless λ̂ = λ·C_α/C_fit, with warm starts and perturbed
//! starts, ε-constraint fills where the penalty path jumps, and the SLSQP polish with its multiplier self-check.
//!
//! The ε-constraints are over the variation components: with `weight_time_vary = "alpha"` (β shared, F_β = 0) the
//! one component F_var = F_α + F_β, λ_β = 0 recorded, and a 1-D front; with `alpha_beta` (R36) the two components
//! F_α and F_β, multipliers (λ_α, λ_β), and the 2-D front over (λ̂_α, λ̂_β).
//!
//! The front's coordinates (S2): u = (F_fit − F_free)/(F_static − F_free), v_α = F_α/F_α,free, v_β = F_β/F_β,free,
//! "free" the point at λ̂_min ((λ̂_min, λ̂_min) in 2-D); a term whose denominator is 0 is 0. The distance of two
//! points is the largest of |Δu|, |Δv_α|, |Δv_β| ("exceeds the tolerance in (u, v_α, v_β)", ruling R70).
//!
//! 1-D (ruling R71): the list λ = ∞, λ̂ = 1, λ̂_min, solved in that order, each warm-started from the one before. Then
//! passes: every neighbour pair above `weight_time_front_tol`, in list order, gets one insertion, computed from the
//! list as it was at the start of the pass (so the passes, not thread timing, fix the result, A5): next to λ = ∞
//! the point at min(10·λ̂, λ̂_max) warm-started from its finite neighbour (none once λ̂_max is reached); between two
//! path points whose λ̂ differ by at least a factor 1 + 1e-3 the point at √(λ̂_a·λ̂_b) warm-started from the one of
//! larger λ̂; otherwise (a jump, or a pair with a fill point) ⌈d/tol⌉ − 1 ε-constraint fills at evenly spaced ε,
//! warm-started along the chain from the end of lower ε. A pair whose ε differ by at most 1e-3 relative is not
//! split further and is counted as unresolved. When a pass's insertions do not all fit under the point cap, the
//! pairs of largest distance go first (ties: list order).
//!
//! 2-D (ruling R72): corners (1, 1) from λ = ∞, (1, λ̂_min) and (λ̂_min, 1) from (1, 1), (λ̂_min, λ̂_min) from
//! (λ̂_min, 1). Towards λ = ∞, as the 1-D ×10 steps: while the corner (top, top) is farther than the tolerance from
//! λ = ∞ and top < λ̂_max, a new top row and column at top′ = min(10·top, λ̂_max): (top′, top′) from (top, top), the
//! row (top′, b) down the axis each from the one before, the column (a, top′) each from (a, top). The rectangles
//! are the cells of that axis. Passes over the rectangles in list order: a rectangle with an edge above the tolerance whose λ̂ differ by
//! at least 1 + 1e-3 along it is split at the geometric mean along that axis (both axes: four children); its new
//! corners (shared ones once) are solved in parallel, each warm-started from the nearest existing corner in
//! (ln λ̂_α, ln λ̂_β) (ties: the larger λ̂). Edges above the tolerance with λ̂ closer than 1 + 1e-3 are jumps: after
//! the passes each is filled as a 1-D chain (both ε evenly spaced between its corners). Listed: λ = ∞, the corners
//! by λ̂_α then λ̂_β descending, then each jump's fills.
//!
//! The point cap `weight_time_max_points` counts every point, λ = ∞ included; an insertion that does not fit is
//! not made and `reached_max_points` is set.
use crate::config::{KinoptConfig, TfoptConfig, WeightTimeConfig};
use crate::progress::{emit, Progress, ProgressEvent};
use crate::rng::SplitMix;
use crate::smooth::objective::{SmoothObjective, SmoothValue, SmoothWorkspace, Variation, Vary};
use crate::smooth::scale::{scales, Scales};
use crate::smooth::shift::{smooth_solve, solve_phi};
use crate::smooth::spg::{pg_test, SpgStatus, Stop, SPG_MAXITER};
use crate::warning::Warning;
use basin::{
    BoxBounds, ConstraintJacobian, ConstraintSet, ConstraintSolveError, CostFunction, DenseMatrix,
    Executor, Gradient, LinearBlock, NonlinearInequalityValues, Slsqp, State,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::convert::Infallible;

/// The default upper end of `weight_time_lambda_range`.
const LAMBDA_HI_DEFAULT: f64 = 1e6;
/// RNG stream of the perturbed starts of path points (`perturbed_key`).
const STREAM_SMOOTH: u64 = 2;
/// RNG stream of the perturbed starts of fills.
const STREAM_FILL: u64 = 3;
/// Augmented Lagrangian (fills): outer iterations, and the stop rule |max(c, −μ/ρ)| ≤ AL_TOL·ε (ruling R33).
pub const AL_MAX_OUTER: usize = 50;
/// The augmented Lagrangian's relative stop: |max(c, −μ/ρ)| ≤ AL_TOL·ε.
pub const AL_TOL: f64 = 1e-6;
/// The multiplier self-check of a polished point (ACCEPTANCE A9): |μ − λ| ≤ this·λ, μ from the point (R86).
pub const POLISH_MU_REL: f64 = 1e-4;
/// Neighbours whose λ̂ differ by less than this factor are a jump of the penalty path (S2).
pub const JUMP_RATIO: f64 = 1.0 + 1e-3;
/// The same in L1, where a pair still above the tolerance is bisected down to this λ̂ ratio (there are no fills):
/// below it the pair is a jump of the penalty path, counted as unresolved.
pub const L1_JUMP_RATIO: f64 = 1.0 + 1e-9;

/// What the front needs besides the smooth objective.
#[derive(Debug, Clone, PartialEq)]
pub struct FrontSettings {
    /// [λ̂_min, λ̂_max].
    pub lambda_range: [f64; 2],
    /// Largest normalised distance between front neighbours (`weight_time_front_tol`, S2).
    pub front_tol: f64,
    /// The front's point cap (`weight_time_max_points`).
    pub max_points: usize,
    /// Perturbed starts per path point, besides the warm start.
    pub starts: usize,
    /// Polish the selected point with SLSQP up to this many variables.
    pub polish_max_vars: usize,
    /// Perturbation: N(0, jitter_scale)·(upper − lower) per entry, then projected.
    pub jitter_scale: f64,
    /// Seed of the perturbed starts.
    pub seed: u64,
    /// SPG's iteration cap per start.
    pub max_iter: usize,
    /// SLSQP accuracy and iteration cap of the polish (the preset's static solver settings).
    pub polish_accuracy: f64,
    /// SLSQP iteration cap of the polish.
    pub polish_maxiter: u64,
    /// `weight_time_numerics = "refined"` (R107).
    pub refined: bool,
}

impl FrontSettings {
    fn new(wt: &WeightTimeConfig, jitter_scale: f64, seed: u64, acc: f64, maxiter: u64) -> Self {
        FrontSettings {
            lambda_range: wt.lambda_range,
            front_tol: wt.front_tol,
            max_points: wt.max_points(),
            starts: wt.starts,
            polish_max_vars: wt.polish_max_vars,
            jitter_scale,
            seed,
            max_iter: SPG_MAXITER,
            polish_accuracy: acc,
            polish_maxiter: maxiter,
            refined: wt.numerics == "refined",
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
    /// A point of the penalty path, at its λ̂.
    Path,
    /// An ε-constraint point filling a jump of the path (augmented Lagrangian).
    GapFill,
}

impl Source {
    /// The `source` column's value: `path` or `gap_fill`.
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
    /// The start's Θ at the end of SPG (and Newton).
    pub theta: Vec<f64>,
    /// Φ and its terms at `theta`.
    pub value: SmoothValue,
    /// ‖P(Θ − ∇Φ) − Θ‖∞, SPG_PG_TOL·max(S, ‖∇Φ‖∞) (S4), PG_FLOOR (amendment 5).
    pub pg: f64,
    /// SPG_PG_TOL·max(S, ‖∇Φ‖∞) (S4).
    pub pg_tol: f64,
    /// PG_FLOOR (amendment 5).
    pub pg_floor: f64,
    /// SPG iterations.
    pub iterations: usize,
    /// Objective evaluations.
    pub evaluations: usize,
    /// Projected Newton iterations after SPG reached its limit (R65; 0 when it did not run).
    pub newton_iterations: usize,
    /// How SPG ended.
    pub status: SpgStatus,
    /// pg ≤ max(pg_tol, pg_floor).
    pub kkt_passed: bool,
    /// Amendment 9's status (A9).
    pub kkt_status: KktStatus,
}

/// A point's KKT status (ACCEPTANCE amendment 9): `Kkt` pg ≤ SPG_PG_TOL·max(S, ‖∇Φ‖∞); `Precision` otherwise, with
/// pg ≤ PG_FLOOR or the ulp probe passing; `Fail` otherwise. A9 passes a point unless it is `Fail`. The solver's own
/// decisions keep `kkt_passed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KktStatus {
    /// pg ≤ SPG_PG_TOL·max(S, ‖∇Φ‖∞).
    Kkt,
    /// pg above the tolerance but within PG_FLOOR, or the ulp probe passes.
    Precision,
    /// Neither: the point fails A9.
    Fail,
}

impl KktStatus {
    /// The status's name: `kkt`, `precision` or `fail`.
    pub fn as_str(self) -> &'static str {
        match self {
            KktStatus::Kkt => "kkt",
            KktStatus::Precision => "precision",
            KktStatus::Fail => "fail",
        }
    }
    /// Every status but `Fail` passes A9.
    pub fn passed(self) -> bool {
        self != KktStatus::Fail
    }
}

/// Amendment 9's probe: C·ulp of Φ, the steps 2⁻ᵏ for k = 0..=PROBE_STEPS.
pub const PROBE_C: f64 = 4.0;
/// Amendment 9's probe: the largest k of the steps 2⁻ᵏ.
pub const PROBE_STEPS: i32 = 52;

impl SmoothStart {
    /// The tolerance of the KKT verdict: max(pg_tol, pg_floor).
    pub fn pg_eff(&self) -> f64 {
        self.pg_tol.max(self.pg_floor)
    }
}

/// The augmented Lagrangian of a fill point.
#[derive(Debug, Clone, PartialEq)]
pub struct GapFill {
    /// The ε asked for, per variation component (`SmoothObjective::n_comp`).
    pub eps_target: Vec<f64>,
    /// Augmented-Lagrangian outer iterations run.
    pub outer_iterations: usize,
    /// |max(c, −μ/ρ)| ≤ AL_TOL·ε for every component, with the inner SPG converged.
    pub converged: bool,
}

/// The multiplier self-check of one ε-constraint of a polished point.
#[derive(Debug, Clone, PartialEq)]
pub struct Multiplier {
    /// The variation component (0: F_var or F_α; 1: F_β).
    pub component: usize,
    /// ε of this component: F_c at the point.
    pub eps: f64,
    /// The point's λ of this component.
    pub lambda: f64,
    /// The multiplier from the point (R86, spec §6 S2): the Chebyshev fit on the free set (R90).
    pub mu: f64,
    /// SLSQP's multiplier (basin: L = f + μ c, c ≤ 0), reported beside μ (R86).
    pub mu_slsqp: f64,
    /// |μ − λ| / λ.
    pub rel_err: f64,
    /// |μ − λ| ≤ POLISH_MU_REL·λ.
    pub passed: bool,
}

/// The SLSQP polish of a front point on min F_fit s.t. F_c ≤ ε_c (the components with ε_c > 0).
#[derive(Debug, Clone, PartialEq)]
pub struct Polish {
    /// SLSQP's Θ.
    pub theta: Vec<f64>,
    /// Φ and its terms at SLSQP's Θ.
    pub value: SmoothValue,
    /// SLSQP reported convergence.
    pub converged: bool,
    /// SLSQP's message.
    pub message: String,
    /// SLSQP iterations.
    pub nit: u64,
    /// The multiplier self-check of each ε-constraint.
    pub multipliers: Vec<Multiplier>,
    /// ‖P_N(∇F_fit + c·ξ + Σ_c μ_c∇F_c)‖∞ on the free set at μ (R86) and its bound max(SPG_PG_TOL·max(S, ‖∇Φ‖∞),
    /// PG_FLOOR).
    pub residual: f64,
    /// The residual's bound: max(SPG_PG_TOL·max(S, ‖∇Φ‖∞), PG_FLOOR).
    pub residual_tol: f64,
    /// SLSQP's confirmation (R86): F_fit(point) − F_fit(SLSQP) against its accuracy (polish_accuracy·f0), and
    /// ‖θ_SLSQP − θ‖∞ against 1e-6·max(1, ‖θ‖∞).
    pub fit_drop: f64,
    /// polish_accuracy·f0: the largest drop of F_fit SLSQP may find.
    pub fit_drop_tol: f64,
    /// ‖θ_SLSQP − θ‖∞.
    pub theta_move: f64,
    /// 1e-6·max(1, ‖θ‖∞).
    pub theta_move_tol: f64,
    /// fit_drop ≤ fit_drop_tol and theta_move ≤ theta_move_tol.
    pub confirmed: bool,
    /// Every multiplier passed, the residual is within its bound and SLSQP confirmed the point (A9, amendment 8).
    pub passed: bool,
}

/// A point of the front.
#[derive(Debug, Clone, PartialEq)]
pub struct FrontPoint {
    /// Dimensionless λ̂ (S1; for a fill, λ·C/C_fit of its multipliers) and λ.
    pub lambda_hat_alpha: f64,
    /// λ̂ of F_β (vary = alpha_beta; else 0).
    pub lambda_hat_beta: f64,
    /// λ of F_α (or of F_var with vary = alpha).
    pub lambda_alpha: f64,
    /// λ of F_β.
    pub lambda_beta: f64,
    /// ε of the ε-constraint problem the point solves: F_α and F_β at the point.
    pub eps_alpha: f64,
    /// ε of F_β: F_β at the point.
    pub eps_beta: f64,
    /// F_fit at the point.
    pub fit: f64,
    /// F_α at the point.
    pub f_alpha: f64,
    /// F_β at the point.
    pub f_beta: f64,
    /// The normalised coordinates (S2).
    pub u: f64,
    /// F_α normalised by the free point's F_α (S2).
    pub v_alpha: f64,
    /// F_β normalised by the free point's F_β.
    pub v_beta: f64,
    /// The selected start's projected-gradient KKT test passed.
    pub kkt_passed: bool,
    /// Amendment 9's status (A9).
    pub kkt_status: KktStatus,
    /// `path` or `gap_fill`.
    pub source: Source,
    /// The point's Θ (its selected start).
    pub theta: Vec<f64>,
    /// Every start (bands, task 9d); empty for the λ = ∞ point.
    pub starts: Vec<SmoothStart>,
    /// Index into `starts` of the point's Θ (None for λ = ∞).
    pub selected_start: Option<usize>,
    /// The fill's augmented Lagrangian (fills only).
    pub gap_fill: Option<GapFill>,
    /// The SLSQP polish (the selected point only, up to `polish_max_vars` variables).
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

    /// λ per variation component: `[λ_α]` or `[λ_α, λ_β]`.
    pub fn lam_comp(&self, so: &SmoothObjective) -> Vec<f64> {
        match so.vary() {
            Vary::Alpha => vec![self.lambda_alpha],
            Vary::AlphaBeta => vec![self.lambda_alpha, self.lambda_beta],
        }
    }

    /// The selected start (None for λ = ∞).
    pub fn selected(&self) -> Option<&SmoothStart> {
        self.selected_start.map(|k| &self.starts[k])
    }
}

/// The front.
#[derive(Debug, Clone, PartialEq)]
pub struct Front {
    /// F_fit of the static solution tiled (= its static objective, R30).
    pub f_static: f64,
    /// The scales of the front: C_fit, C_α, C_β (S1), S (S4) and, in L1, λ_max.
    pub scales: Scales,
    /// F_fit, F_α, F_β of the free point (S2's normaliser).
    pub free: (f64, f64, f64),
    /// The points: the λ = ∞ point first, then the path points (in path order on a 1-D front), then the fills.
    pub points: Vec<FrontPoint>,
    /// The front reached `max_points`.
    pub reached_max_points: bool,
    /// Neighbour pairs still above the tolerance that cannot be split (ε within 1e-3, or λ̂_max reached).
    pub unresolved: usize,
    /// R66: points whose solution the re-solve of dominated points changed, points still dominated after it, and
    /// neighbour pairs above the tolerance after it (S2's distances re-checked).
    pub resolved: usize,
    /// Points dominated before the first re-solve round.
    pub dominated_before: usize,
    /// Points still dominated after the re-solve rounds (R66).
    pub dominated: usize,
    /// Neighbour pairs above the tolerance after the re-solve rounds.
    pub over_tol: usize,
    /// S6: why the front is the static point alone; goes to the manifest.
    pub warnings: Vec<Warning>,
}

impl SmoothObjective {
    /// The λ̂ ratio under which a pair is not split on the path.
    fn jump_ratio(&self) -> f64 {
        match self.variation_kind() {
            Variation::L1 => L1_JUMP_RATIO,
            Variation::L2 => JUMP_RATIO,
        }
    }

    /// Whether (λ̂_α, λ̂_β) is the L1 front's static end: every component λ̂ ≥ 1.
    fn l1_static(&self, hat: (f64, f64)) -> bool {
        self.variation_kind() == Variation::L1
            && hat.0 >= 1.0
            && (hat.1 >= 1.0 || self.scales().is_none_or(|sc| sc.c_beta == 0.0))
    }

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
        let floor = self.pg_floor(&res.x, lam);
        let kkt_status = self.kkt_status(&res.x, lam, res.pg, res.tol, floor, sw);
        SmoothStart {
            start_id: id,
            kkt_passed: res.pg <= res.tol.max(floor),
            kkt_status,
            value,
            pg: res.pg,
            pg_tol: res.tol,
            pg_floor: floor,
            iterations: res.iterations,
            evaluations: res.evaluations,
            newton_iterations: res.newton_iterations,
            status: res.status,
            theta: res.x,
        }
    }

    /// The λ-relative stop of points the polish will check (spec §6, R34, R36): the least over the components with
    /// a finite μ_c > 0 of 1e-5·μ_c·‖∇F_c‖∞ at x (1-D: 1e-5·λ·‖∇(F_α + F_β)‖∞).
    /// Infinite in L1, which has no polish.
    pub fn polish_stop(&self, mu: &[f64], x: &[f64]) -> f64 {
        let mut out = f64::INFINITY;
        if self.variation_kind() == Variation::L1 {
            return out;
        }
        let live = self.live(x);
        for (c, &m) in mu.iter().enumerate() {
            if m.is_finite() && m > 0.0 && live[c] {
                let mut g = vec![0.0; x.len()];
                self.variation(x, self.comp_weight(c, 1.0), Some(&mut g));
                out = out.min(1e-5 * m * g.iter().fold(0.0f64, |a, v| a.max(v.abs())));
            }
        }
        out
    }

    /// The components whose variation is above what rounding θ once can produce (ruling R73): F_c > ½·n·‖∇²F_c‖∞·
    /// (ε_mach‖x‖∞)², the bound on F_c of a perturbation |δθᵢ| ≤ ε_mach‖x‖∞ (the reasoning of amendment 5). Below
    /// it the constraint F_c ≤ ε_c is the degenerate F_c = 0 (θ_c constant over t, typically at a bound): the polish
    /// does not constrain it and the λ-relative stop does not use it. Before the scales are set: F_c > 0.
    pub fn live(&self, x: &[f64]) -> Vec<bool> {
        let fc = self.f_comp(x);
        let xi = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let r = crate::smooth::scale::EPS_MACH * xi;
        (0..fc.len())
            .map(|c| {
                let h = self.scales().map_or(0.0, |sc| {
                    if c == 0 {
                        sc.hess_inf_alpha
                    } else {
                        sc.hess_inf_beta
                    }
                });
                fc[c] > 0.5 * x.len() as f64 * h * r * r
            })
            .collect()
    }

    /// PG_FLOOR at x (amendment 5; 0 before the scales are set).
    pub fn pg_floor(&self, x: &[f64], lam: (f64, f64)) -> f64 {
        self.scales().map_or(0.0, |sc| sc.pg_floor(x, lam))
    }

    /// Amendment 9's status of x, given its pg, SPG_PG_TOL and PG_FLOOR.
    pub fn kkt_status(
        &self,
        x: &[f64],
        lam: (f64, f64),
        pg: f64,
        tol: f64,
        floor: f64,
        sw: &mut SmoothWorkspace,
    ) -> KktStatus {
        if pg <= tol {
            KktStatus::Kkt
        } else if pg <= floor || self.probe(x, lam, sw) {
            KktStatus::Precision
        } else {
            KktStatus::Fail
        }
    }

    /// Amendment 9's probe: no step s = 2⁻ᵏ (k = 0..=52) along d = P(x − ∇Φ) − x lowers Φ_λ by more than 4 ulp of
    /// Φ_λ(x), Φ_λ as the solver evaluates it: `eval`'s φ, which already holds h (loss 5's c|β| is in F_fit; in L1,
    /// λF¹ too). Adding h again counted it twice (found in phase 1 of the L1 variation; no fixture point's verdict
    /// came from the probe, all being `kkt`).
    pub fn probe(&self, x: &[f64], lam: (f64, f64), sw: &mut SmoothWorkspace) -> bool {
        let n = x.len();
        let mut g = vec![0.0; n];
        let v0 = self.eval(x, lam, Some(&mut g), sw);
        let phi = |so: &Self, y: &[f64], sw: &mut SmoothWorkspace| so.eval(y, lam, None, sw).phi;
        let f0 = v0.phi;
        let (mut buf, mut p) = (vec![0.0; n], vec![0.0; n]);
        pg_test(&self.domain_for(lam), x, &g, &mut buf, &mut p, sw);
        let ulp = |v: f64| {
            let a = v.abs();
            f64::from_bits(a.to_bits() + 1) - a
        };
        let bound = f0 - PROBE_C * ulp(f0);
        let mut y = vec![0.0; n];
        for k in 0..=PROBE_STEPS {
            let step = 2f64.powi(-k);
            for i in 0..n {
                y[i] = x[i] + step * (p[i] - x[i]);
            }
            if phi(self, &y, sw) < bound {
                return false;
            }
        }
        true
    }

    /// The projected-gradient test of Φ_λ at x: (‖P(x − ∇Φ) − x‖∞, its tolerance).
    pub fn kkt(&self, x: &[f64], lam: (f64, f64), sw: &mut SmoothWorkspace) -> (f64, f64) {
        let n = x.len();
        let mut g = vec![0.0; n];
        self.eval(x, lam, Some(&mut g), sw);
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        pg_test(&self.domain_for(lam), x, &g, &mut a, &mut b, sw)
    }
}

/// A point's λ̂ as one RNG key word (λ̂ of path points is data-free: the grid of S1/S2 and its geometric means).
fn hat_word(p: &FrontPoint) -> u64 {
    p.lambda_hat_alpha.to_bits() ^ p.lambda_hat_beta.to_bits().rotate_left(32)
}

/// A start perturbed around x, keyed (ruling R84) by where the point sits on the front, not by the order the front
/// was built in: path points [STREAM_SMOOTH, bits of λ̂_α, bits of λ̂_β, start]; fills [STREAM_FILL, λ̂ word of the
/// path point before, of the path point after, offset << 40 | fill << 20 | start]. A decision taken differently
/// elsewhere (a pair just over the tolerance in one run, under it in another) then changes no other point's starts
/// (A5, A14).
fn perturbed_key(so: &SmoothObjective, x: &[f64], s: &FrontSettings, key: [u64; 4]) -> Vec<f64> {
    let mut r = SplitMix::new(s.seed, key);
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
        let r = solve_phi(
            so,
            x0,
            lam,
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

/// Starts whose Φ (fills: F_fit) lie within this share of the lowest are one minimum reached to the solver's accuracy
/// (ruling R85): measured 1e-11 relative between starts of one minimum, 1e-3 to 1e-1 between minima.
pub const SELECT_REL: f64 = 1e-8;

/// The lowest start id among `ids` whose value is within `SELECT_REL` of the lowest (R85); None for no ids.
fn lowest_within(ids: impl Iterator<Item = (usize, f64)> + Clone) -> Option<usize> {
    let m = ids.clone().map(|(_, v)| v).fold(f64::INFINITY, f64::min);
    ids.filter(|&(_, v)| v <= m + SELECT_REL * m.abs())
        .map(|(i, _)| i)
        .min()
}

/// The selected start: among those that passed the projected-gradient test (else among all), the lowest start id
/// whose Φ is within `SELECT_REL` of the lowest Φ (R85), so the choice between starts that reached one minimum does
/// not follow their last bits (A14).
pub fn select(starts: &[SmoothStart]) -> usize {
    let best = |pass: bool| {
        lowest_within(
            starts
                .iter()
                .filter(move |s| !pass || s.kkt_passed)
                .map(|s| (s.start_id, s.value.phi)),
        )
    };
    best(true).or_else(|| best(false)).unwrap()
}

fn point(lam: (f64, f64), source: Source, starts: Vec<SmoothStart>, selected: usize) -> FrontPoint {
    let s = &starts[selected];
    FrontPoint {
        lambda_hat_alpha: f64::NAN,
        lambda_hat_beta: f64::NAN,
        lambda_alpha: lam.0,
        lambda_beta: lam.1,
        u: f64::NAN,
        v_alpha: f64::NAN,
        v_beta: f64::NAN,
        eps_alpha: s.value.f_alpha,
        eps_beta: s.value.f_beta,
        fit: s.value.fit,
        f_alpha: s.value.f_alpha,
        f_beta: s.value.f_beta,
        kkt_passed: s.kkt_passed,
        kkt_status: s.kkt_status,
        source,
        theta: s.theta.clone(),
        selected_start: Some(selected),
        starts,
        gap_fill: None,
        polish: None,
    }
}

/// The S2 normaliser.
struct Norm {
    f_free: f64,
    f_static: f64,
    fa_free: f64,
    fb_free: f64,
}

impl Norm {
    fn set(&self, p: &mut FrontPoint) {
        let r = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        p.u = r(p.fit - self.f_free, self.f_static - self.f_free);
        p.v_alpha = r(p.f_alpha, self.fa_free);
        p.v_beta = r(p.f_beta, self.fb_free);
    }
}

fn dist(a: &FrontPoint, b: &FrontPoint) -> f64 {
    [a.u - b.u, a.v_alpha - b.v_alpha, a.v_beta - b.v_beta]
        .iter()
        .fold(0.0f64, |m, x| m.max(x.abs()))
}

/// λ̂ from λ (S1): λ·C/C_fit per component.
fn hat_of(sc: &Scales, lam: (f64, f64)) -> (f64, f64) {
    (
        lam.0 * sc.c_alpha / sc.c_fit,
        if sc.c_beta > 0.0 {
            lam.1 * sc.c_beta / sc.c_fit
        } else {
            0.0
        },
    )
}

/// A path point at λ̂: the warm start and the perturbed starts (keyed by λ̂).
fn solve_path(
    so: &SmoothObjective,
    hat: (f64, f64),
    warm: &[f64],
    s: &FrontSettings,
) -> FrontPoint {
    solve_path_from(so, hat, warm, &[], s)
}

/// `solve_path` with further warm starts `more` after the first (R107, refined mode: the other points around the
/// new one, so that where two minima coexist the point takes the one of lower Φ whichever side it is reached
/// from); the perturbed starts stay around `warm`.
fn solve_path_from(
    so: &SmoothObjective,
    hat: (f64, f64),
    warm: &[f64],
    more: &[&[f64]],
    s: &FrontSettings,
) -> FrontPoint {
    let sc = so.scales().expect("the front sets the scales");
    let lam = sc.lambda(hat);
    let x0s: Vec<Vec<f64>> = std::iter::once(warm.to_vec())
        .chain(more.iter().map(|x| x.to_vec()))
        .chain((1..=s.starts).map(|r| {
            perturbed_key(
                so,
                warm,
                s,
                [STREAM_SMOOTH, hat.0.to_bits(), hat.1.to_bits(), r as u64],
            )
        }))
        .collect();
    let starts = if so.l1_static(hat) {
        // L1, λ̂ ≥ 1: the point is the static solution by the definition of λ_max (`warm`, the static solution
        // tiled, taken as it is: a solve would first project it, which can move its last bit). No perturbed starts.
        let mut sw = so.workspace();
        let (pg, tol) = so.kkt(warm, lam, &mut sw);
        let r = crate::smooth::spg::SpgResult {
            x: warm.to_vec(),
            phi: so.eval(warm, lam, None, &mut sw).phi,
            pg,
            tol,
            stop_tol: tol,
            iterations: 0,
            evaluations: 1,
            newton_iterations: 0,
            status: SpgStatus::Converged,
        };
        vec![so.start_from(0, r, lam, &mut sw)]
    } else {
        run_starts(so, &x0s, lam, s)
    };
    let sel = select(&starts);
    let mut p = point(lam, Source::Path, starts, sel);
    (p.lambda_hat_alpha, p.lambda_hat_beta) = (hat.0, if sc.c_beta > 0.0 { hat.1 } else { 0.0 });
    p
}

/// `n` ε-constraint fills between a and b at evenly spaced ε, warm-started along the chain from the end of lower ε
/// (the first component's), μ₀ interpolated in ln λ (linearly where a λ is 0); listed from a towards b. Each fill
/// runs from the warm start and `starts` perturbed starts (spec S2), in parallel; selected (ruling R77: the starts end
/// at different multipliers, so Φ does not compare them): converged with the KKT test passed, then the lowest F_fit
/// (within `SELECT_REL`: the lower start, R85), whose multipliers are the point's λ and whose Θ warms
/// the next fill.
fn solve_fills(
    so: &SmoothObjective,
    a: &FrontPoint,
    b: &FrontPoint,
    n: usize,
    s: &FrontSettings,
    key: [u64; 3],
) -> Vec<FrontPoint> {
    let sc = so.scales().expect("the front sets the scales");
    let flip = b.eps_comp(so)[0] < a.eps_comp(so)[0];
    let (lo, hi) = if flip { (b, a) } else { (a, b) };
    let (e_lo, e_hi) = (lo.eps_comp(so), hi.eps_comp(so));
    let (l_lo, l_hi) = (lo.lam_comp(so), hi.lam_comp(so));
    let mut out = Vec::with_capacity(n);
    let mut x = lo.theta.clone();
    for k in 1..=n {
        let f = k as f64 / (n + 1) as f64;
        let eps: Vec<f64> = (0..e_lo.len())
            .map(|c| e_lo[c] + f * (e_hi[c] - e_lo[c]))
            .collect();
        let mu0: Vec<f64> = (0..e_lo.len())
            .map(|c| {
                if l_lo[c] > 0.0 && l_hi[c] > 0.0 {
                    (l_lo[c].ln() + f * (l_hi[c].ln() - l_lo[c].ln())).exp()
                } else {
                    l_lo[c] + f * (l_hi[c] - l_lo[c])
                }
            })
            .collect();
        let x0s: Vec<Vec<f64>> = std::iter::once(x.clone())
            .chain((1..=s.starts).map(|r| {
                perturbed_key(
                    so,
                    &x,
                    s,
                    [
                        STREAM_FILL,
                        key[0],
                        key[1],
                        (key[2] << 40) | ((k as u64) << 20) | r as u64,
                    ],
                )
            }))
            .collect();
        let runs = par_map(&x0s, |x0| {
            let mut sw = so.workspace();
            augmented_lagrangian(so, x0, &eps, &mu0, s, &mut sw)
        });
        let ok = |q: usize| runs[q].1.converged && runs[q].0.kkt_passed;
        let among = |pass: bool| {
            lowest_within(
                (0..runs.len())
                    .filter(move |&q| !pass || ok(q))
                    .map(|q| (q, runs[q].0.value.fit)),
            )
        };
        let sel = among(true).or_else(|| among(false)).unwrap();
        let (gf, mu) = (runs[sel].1.clone(), runs[sel].2.clone());
        let starts: Vec<SmoothStart> = runs
            .into_iter()
            .enumerate()
            .map(|(i, (mut st, _, _))| {
                st.start_id = i;
                st
            })
            .collect();
        x = starts[sel].theta.clone();
        let lam = so.lam_of(&mu);
        let mut p = point(lam, Source::GapFill, starts, sel);
        (p.lambda_hat_alpha, p.lambda_hat_beta) = hat_of(sc, lam);
        p.gap_fill = Some(gf);
        out.push(p);
    }
    if flip {
        out.reverse();
    }
    out
}

/// What a pass does with one neighbour pair above the tolerance.
enum Insert {
    /// A path point at λ̂ = hat warm-started from point `warm` (refined mode: and from `other`).
    Path {
        hat: f64,
        warm: usize,
        other: usize,
    },
    Fill {
        n: usize,
    },
}

pub(crate) fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "native")]
    {
        use rayon::prelude::*;
        items.par_iter().map(f).collect()
    }
    #[cfg(not(feature = "native"))]
    {
        items.iter().map(f).collect()
    }
}

/// The 1-D refinement of a list (ruling R71). With `path` false (a 2-D jump chain) every pair is filled. Returns
/// the number of unresolved pairs.
#[allow(clippy::too_many_arguments)]
fn refine_list(
    so: &SmoothObjective,
    list: &mut Vec<FrontPoint>,
    path: bool,
    norm: &Norm,
    s: &FrontSettings,
    budget: &mut usize,
    reached: &mut bool,
    grown: &dyn Fn(usize),
) -> usize {
    let mut stuck = vec![false; list.len()];
    loop {
        let mut jobs: Vec<(usize, Insert, f64)> = Vec::new();
        for k in 0..list.len() - 1 {
            let (a, b) = (&list[k], &list[k + 1]);
            let d = dist(a, b);
            if stuck[k] || d <= s.front_tol {
                continue;
            }
            let job = if path && !a.lambda_alpha.is_finite() {
                if b.lambda_hat_alpha >= s.lambda_range[1] {
                    stuck[k] = true;
                    continue;
                }
                Insert::Path {
                    hat: (10.0 * b.lambda_hat_alpha).min(s.lambda_range[1]),
                    warm: k + 1,
                    other: k,
                }
            } else if path
                && a.source == Source::Path
                && b.source == Source::Path
                && a.lambda_hat_alpha / b.lambda_hat_alpha >= so.jump_ratio()
            {
                Insert::Path {
                    hat: (a.lambda_hat_alpha * b.lambda_hat_alpha).sqrt(),
                    warm: k,
                    other: k + 1,
                }
            } else if so.variation_kind() == Variation::L1 {
                // no augmented-Lagrangian fill in L1: the pair is a jump (the merit of a nonsmooth F¹ is not
                // prox-friendly)
                stuck[k] = true;
                continue;
            } else {
                let (ea, eb) = (a.eps_comp(so), b.eps_comp(so));
                let close = (0..ea.len())
                    .all(|c| (eb[c] - ea[c]).abs() <= 1e-3 * ea[c].abs().max(eb[c].abs()));
                if close {
                    stuck[k] = true;
                    continue;
                }
                Insert::Fill {
                    n: ((d / s.front_tol).ceil() as usize).saturating_sub(1).max(1),
                }
            };
            jobs.push((k, job, d));
        }
        let need = |j: &Insert| match *j {
            Insert::Path { .. } => 1,
            Insert::Fill { n } => n,
        };
        let mut take: usize = jobs.iter().map(|j| need(&j.1)).sum();
        if take > *budget {
            // not all fit: the largest distances first (ties: list order), then back in list order
            *reached = true;
            let mut order: Vec<usize> = (0..jobs.len()).collect();
            order.sort_by(|&x, &y| jobs[y].2.total_cmp(&jobs[x].2).then(x.cmp(&y)));
            let mut keep = vec![false; jobs.len()];
            take = 0;
            for q in order {
                let n = need(&jobs[q].1);
                if take + n <= *budget {
                    take += n;
                    keep[q] = true;
                }
            }
            let mut q = 0;
            jobs.retain(|_| {
                q += 1;
                keep[q - 1]
            });
        }
        let jobs: Vec<(usize, Insert)> = jobs.into_iter().map(|(k, j, _)| (k, j)).collect();
        if jobs.is_empty() {
            break;
        }
        *budget -= take;
        // a fill's key: the path points around it and its offset from the one before
        let fill_key = |k: usize| {
            let a = (0..=k)
                .rev()
                .find(|&i| list[i].source == Source::Path)
                .unwrap_or(0);
            let b = (k + 1..list.len())
                .find(|&i| list[i].source == Source::Path)
                .unwrap_or(list.len() - 1);
            [hat_word(&list[a]), hat_word(&list[b]), (k - a) as u64]
        };
        let keys: Vec<[u64; 3]> = jobs.iter().map(|&(k, _)| fill_key(k)).collect();
        let idx: Vec<usize> = (0..jobs.len()).collect();
        let lst = &*list;
        let new: Vec<Vec<FrontPoint>> = par_map(&idx, |&q| {
            let (k, ref job) = jobs[q];
            let mut pts = match *job {
                Insert::Path { hat, warm, other } => {
                    let more: &[&[f64]] = if s.refined { &[&lst[other].theta] } else { &[] };
                    vec![solve_path_from(so, (hat, 0.0), &lst[warm].theta, more, s)]
                }
                Insert::Fill { n } => solve_fills(so, &lst[k], &lst[k + 1], n, s, keys[q]),
            };
            pts.iter_mut().for_each(|p| norm.set(p));
            pts
        });
        for ((k, _), pts) in jobs.iter().zip(new).rev() {
            let m = pts.len();
            list.splice(k + 1..k + 1, pts);
            stuck.splice(k + 1..k + 1, std::iter::repeat_n(false, m));
        }
        grown(*budget);
        if *reached {
            break;
        }
    }
    (0..list.len() - 1)
        .filter(|&k| dist(&list[k], &list[k + 1]) > s.front_tol)
        .count()
}

/// The λ = ∞ point: the static solution tiled.
fn static_point(so: &SmoothObjective, x_inf: Vec<f64>, static_kkt: bool) -> FrontPoint {
    let v = so.eval(&x_inf, (0.0, 0.0), None, &mut so.workspace());
    let inf_b = match so.vary() {
        Vary::Alpha => 0.0,
        Vary::AlphaBeta => f64::INFINITY,
    };
    FrontPoint {
        lambda_hat_alpha: f64::INFINITY,
        lambda_hat_beta: inf_b,
        lambda_alpha: f64::INFINITY,
        lambda_beta: inf_b,
        eps_alpha: v.f_alpha,
        eps_beta: v.f_beta,
        fit: v.fit,
        f_alpha: v.f_alpha,
        f_beta: v.f_beta,
        u: 1.0,
        v_alpha: 0.0,
        v_beta: 0.0,
        kkt_passed: static_kkt,
        // the λ = ∞ point is the static solution: its verdict is the static solve's (A7)
        kkt_status: if static_kkt {
            KktStatus::Kkt
        } else {
            KktStatus::Fail
        },
        source: Source::Path,
        theta: x_inf,
        starts: Vec::new(),
        selected_start: None,
        gap_fill: None,
        polish: None,
    }
}

/// Spec §6 S1–S6 from the static solution θ (our static layout); `static_kkt` is its KKT verdict, which the λ = ∞
/// point carries. Sets the problem's scales on `so` (S4 applies from here on).
/// `progress` gets `FrontPoint { done, total }` as the front grows: `total` is the point cap (the front is adaptive,
/// so its size is known only at the end, where `done == total` is sent once).
pub fn front(
    so: &mut SmoothObjective,
    theta_static: &[f64],
    static_kkt: bool,
    s: &FrontSettings,
    progress: Option<Progress>,
) -> Front {
    let out = front_points(so, theta_static, static_kkt, s, progress);
    let n = out.points.len();
    emit(progress, ProgressEvent::FrontPoint { done: n, total: n });
    out
}

fn front_points(
    so: &mut SmoothObjective,
    theta_static: &[f64],
    static_kkt: bool,
    s: &FrontSettings,
    progress: Option<Progress>,
) -> Front {
    let grown = |budget: usize| {
        emit(
            progress,
            ProgressEvent::FrontPoint {
                done: s.max_points - budget,
                total: s.max_points,
            },
        )
    };
    let l1 = so.variation_kind() == Variation::L1;
    // In L1 every λ̂ ≥ 1 is the static point, so the range's upper end is 1
    let l1_settings;
    let mut l1_hi_ignored = false;
    let s = if l1 {
        l1_hi_ignored = s.lambda_range[1] != LAMBDA_HI_DEFAULT;
        l1_settings = FrontSettings {
            lambda_range: [s.lambda_range[0], 1.0],
            ..s.clone()
        };
        &l1_settings
    } else {
        s
    };
    // R107: in refined mode the front starts from the static solution polished to its projected-gradient limit; in
    // L1 always, as λ_max is defined by the static point's KKT test (SLSQP's stop, on F, does not reach it)
    let polished: Vec<f64>;
    let theta_static = if s.refined || l1 {
        let (xt, _) =
            crate::smooth::shift::refine_static(so, &so.tile(theta_static), &mut so.workspace());
        polished = (0..theta_static.len())
            .map(|p| xt[so.index_at(p, 0)])
            .collect();
        &polished[..]
    } else {
        theta_static
    };
    let sc = scales(so, theta_static);
    so.set_scales(sc);
    let so = &*so;
    let inf = static_point(so, so.tile(theta_static), static_kkt);
    let f_static = inf.fit;
    let mut out = Front {
        f_static,
        scales: sc,
        free: (f_static, inf.f_alpha, inf.f_beta),
        points: vec![inf],
        reached_max_points: false,
        unresolved: 0,
        resolved: 0,
        dominated_before: 0,
        dominated: 0,
        over_tol: 0,
        warnings: Vec::new(),
    };
    if l1_hi_ignored {
        out.warnings.push(Warning::new(
            "smooth_l1_lambda_hi",
            "weight_time_variation = 'l1': the upper end of weight_time_lambda_range has no effect (every λ̂ ≥ 1 \
             is the static point); the front ends at λ̂ = 1",
        ));
    }
    if let Some(why) = sc.degenerate() {
        out.warnings.push(Warning::new(
            "smooth_static_only",
            format!("weight_time_mode = 'smooth': the front is the static point alone: {why}"),
        ));
        return out;
    }
    let mut budget = s.max_points.saturating_sub(1);
    let [lo, hi] = s.lambda_range;
    match so.vary() {
        Vary::Alpha => {
            let mut list = vec![out.points.pop().unwrap()];
            for (q, hat) in [1.0, lo].into_iter().enumerate() {
                if budget == 0 {
                    out.reached_max_points = true;
                    break;
                }
                budget -= 1;
                let p = solve_path(so, (hat, 0.0), &list[q].theta.clone(), s);
                list.push(p);
                grown(budget);
            }
            let free = list.last().unwrap();
            let norm = Norm {
                f_free: free.fit,
                f_static,
                fa_free: free.f_alpha,
                fb_free: free.f_beta,
            };
            out.free = (free.fit, free.f_alpha, free.f_beta);
            list.iter_mut().skip(1).for_each(|p| norm.set(p));
            let mut norm = norm;
            for round in 0.. {
                out.unresolved = refine_list(
                    so,
                    &mut list,
                    true,
                    &norm,
                    s,
                    &mut budget,
                    &mut out.reached_max_points,
                    &grown,
                );
                // R107, refined mode: exchange warm starts between neighbours, then refine again
                if !s.refined || round == EXCHANGE_ROUNDS {
                    break;
                }
                let chain: Vec<usize> = (0..list.len()).collect();
                let nb = neighbours(&list, &[chain], false);
                let all = vec![true; list.len()];
                if exchange(so, s, &mut list, &nb, all) == 0 {
                    break;
                }
                let fr = list
                    .iter()
                    .skip(1)
                    .find(|p| p.lambda_hat_alpha == lo)
                    .unwrap_or(list.last().unwrap());
                norm = Norm {
                    f_free: fr.fit,
                    f_static,
                    fa_free: fr.f_alpha,
                    fb_free: fr.f_beta,
                };
                out.free = (fr.fit, fr.f_alpha, fr.f_beta);
                list.iter_mut().skip(1).for_each(|p| norm.set(p));
            }
            out.points = list;
            let chain: Vec<usize> = (0..out.points.len()).collect();
            let free = (1..out.points.len())
                .find(|&i| out.points[i].lambda_hat_alpha == lo)
                .unwrap_or(out.points.len() - 1);
            let nb = neighbours(&out.points, &[chain], false);
            finish_front(so, s, &mut out, &nb, free);
        }
        Vary::AlphaBeta => {
            let chains = front_2d(so, s, &mut out, budget, lo, hi, &grown);
            if let Some(free) = (1..out.points.len()).find(|&i| {
                out.points[i].lambda_hat_alpha == lo && out.points[i].lambda_hat_beta == lo
            }) {
                let nb = neighbours(&out.points, &chains, true);
                // R107, refined mode: exchange warm starts between neighbours (no further refinement in 2-D)
                if s.refined {
                    let n = out.points.len();
                    exchange(so, s, &mut out.points, &nb, vec![true; n]);
                    let fr = &out.points[free];
                    let norm = Norm {
                        f_free: fr.fit,
                        f_static,
                        fa_free: fr.f_alpha,
                        fb_free: fr.f_beta,
                    };
                    out.free = (fr.fit, fr.f_alpha, fr.f_beta);
                    out.points.iter_mut().skip(1).for_each(|p| norm.set(p));
                }
                finish_front(so, s, &mut out, &nb, free);
            }
        }
    }
    out
}

/// R66 and the re-check of S2's distances over the neighbour pairs.
fn finish_front(
    so: &SmoothObjective,
    s: &FrontSettings,
    out: &mut Front,
    nb: &[Vec<usize>],
    free: usize,
) {
    out.resolved = resolve_dominated(so, s, out, nb, free);
    if s.refined {
        tighten(so, &mut out.points);
        let fr = &out.points[free];
        let norm = Norm {
            f_free: fr.fit,
            f_static: out.f_static,
            fa_free: fr.f_alpha,
            fb_free: fr.f_beta,
        };
        out.free = (fr.fit, fr.f_alpha, fr.f_beta);
        out.points.iter_mut().skip(1).for_each(|p| norm.set(p));
    }
    out.over_tol = (0..nb.len())
        .flat_map(|i| nb[i].iter().filter(move |&&j| j > i).map(move |&j| (i, j)))
        .filter(|&(i, j)| dist(&out.points[i], &out.points[j]) > s.front_tol)
        .count();
}

type Key = (u64, u64);

fn key(a: f64, b: f64) -> Key {
    (a.to_bits(), b.to_bits())
}

fn gmean(a: f64, b: f64) -> f64 {
    ((a.ln() + b.ln()) * 0.5).exp()
}

/// The 2-D front (ruling R72). Returns each jump chain as indices into `out.points` (its corners at the ends).
fn front_2d(
    so: &SmoothObjective,
    s: &FrontSettings,
    out: &mut Front,
    mut budget: usize,
    lo: f64,
    hi: f64,
    grown: &dyn Fn(usize),
) -> Vec<Vec<usize>> {
    let mut corners: BTreeMap<Key, FrontPoint> = BTreeMap::new();
    // one corner, warm-started from `warm` (a corner key; None: λ = ∞)
    let solve = |corners: &mut BTreeMap<Key, FrontPoint>,
                 at: (f64, f64),
                 warm: Option<Key>,
                 budget: &mut usize| {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let x0 = warm.map_or_else(
            || out.points[0].theta.clone(),
            |k| corners[&k].theta.clone(),
        );
        let p = solve_path(so, at, &x0, s);
        corners.insert(key(at.0, at.1), p);
        true
    };
    let init = [
        ((1.0, 1.0), None),
        ((1.0, lo), Some(key(1.0, 1.0))),
        ((lo, 1.0), Some(key(1.0, 1.0))),
        ((lo, lo), Some(key(lo, 1.0))),
    ];
    for (at, warm) in init {
        if !solve(&mut corners, at, warm, &mut budget) {
            out.reached_max_points = true;
            out.points.extend(corners.into_values().rev());
            return Vec::new();
        }
    }
    let free = &corners[&key(lo, lo)];
    let norm = Norm {
        f_free: free.fit,
        f_static: out.f_static,
        fa_free: free.f_alpha,
        fb_free: free.f_beta,
    };
    out.free = (free.fit, free.f_alpha, free.f_beta);
    corners.values_mut().for_each(|p| norm.set(p));
    let mut norm = norm;
    // R107, refined mode: the exchange over the corners, from `new` (keys) and their neighbours, before the next
    // split decision; the normaliser again when the free corner changed
    let (static_pt, f_static) = (out.points[0].clone(), out.f_static);
    let settle = |corners: &mut BTreeMap<Key, FrontPoint>,
                  new: &[Key],
                  norm: &mut Norm,
                  free: &mut (f64, f64, f64)| {
        if !s.refined || new.is_empty() {
            return;
        }
        let keys: Vec<Key> = corners.keys().copied().collect();
        let mut pts: Vec<FrontPoint> = std::iter::once(static_pt.clone())
            .chain(corners.values().cloned())
            .collect();
        let nb = neighbours(&pts, &[], true);
        let mut active = vec![false; pts.len()];
        for k in new {
            let i = 1 + keys.binary_search(k).unwrap();
            active[i] = true;
            nb[i].iter().for_each(|&j| active[j] = true);
        }
        if exchange(so, s, &mut pts, &nb, active) == 0 {
            return;
        }
        for (k, p) in keys.iter().zip(pts.into_iter().skip(1)) {
            corners.insert(*k, p);
        }
        let fr = &corners[&key(lo, lo)];
        if (fr.fit, fr.f_alpha, fr.f_beta) != *free {
            *norm = Norm {
                f_free: fr.fit,
                f_static,
                fa_free: fr.f_alpha,
                fb_free: fr.f_beta,
            };
            *free = (fr.fit, fr.f_alpha, fr.f_beta);
        }
        corners.values_mut().for_each(|p| norm.set(p));
    };
    let init_keys: Vec<Key> = corners.keys().copied().collect();
    settle(&mut corners, &init_keys, &mut norm, &mut out.free);
    // towards λ = ∞: a new top row and column at 10·λ̂_top while the corner (top, top) is farther than the
    // tolerance from λ = ∞ and below λ̂_max
    let mut axis = vec![1.0, lo];
    'grow: while dist(&corners[&key(axis[0], axis[0])], &out.points[0]) > s.front_tol
        && axis[0] < hi
    {
        let (top, nt) = (axis[0], (10.0 * axis[0]).min(hi));
        let mut todo = vec![((nt, nt), key(top, top))];
        let mut prev = (nt, nt);
        for &b in &axis {
            todo.push(((nt, b), key(prev.0, prev.1)));
            prev = (nt, b);
        }
        for &a in &axis {
            todo.push(((a, nt), key(a, top)));
        }
        let mut added = Vec::new();
        for (at, warm) in todo {
            if !solve(&mut corners, at, Some(warm), &mut budget) {
                out.reached_max_points = true;
                corners.values_mut().for_each(|p| norm.set(p));
                settle(&mut corners, &added, &mut norm, &mut out.free);
                break 'grow;
            }
            norm.set(corners.get_mut(&key(at.0, at.1)).unwrap());
            added.push(key(at.0, at.1));
        }
        settle(&mut corners, &added, &mut norm, &mut out.free);
        axis.insert(0, nt);
    }
    // the grid cells of the axis (α_hi, α_lo, β_hi, β_lo), where all four corners exist
    let mut rects: Vec<[f64; 4]> = Vec::new();
    for i in 0..axis.len() - 1 {
        for j in 0..axis.len() - 1 {
            let r = [axis[i], axis[i + 1], axis[j], axis[j + 1]];
            if [(r[0], r[2]), (r[0], r[3]), (r[1], r[2]), (r[1], r[3])]
                .iter()
                .all(|&(a, b)| corners.contains_key(&key(a, b)))
            {
                rects.push(r);
            }
        }
    }
    let mut jumps: Vec<(Key, Key)> = Vec::new();
    let edge_d = |c: &BTreeMap<Key, FrontPoint>, p: Key, q: Key| dist(&c[&p], &c[&q]);
    loop {
        let mut next: Vec<[f64; 4]> = Vec::new();
        let mut pending: Vec<(f64, f64)> = Vec::new();
        let mut split_any = false;
        for (r_i, r) in rects.iter().enumerate() {
            let [ah, al, bh, bl] = *r;
            let a_edges = [(key(ah, bh), key(al, bh)), (key(ah, bl), key(al, bl))];
            let b_edges = [(key(ah, bh), key(ah, bl)), (key(al, bh), key(al, bl))];
            let mut split = [false, false];
            for (ax, edges, ratio) in [(0, a_edges, ah / al), (1, b_edges, bh / bl)] {
                for (p, q) in edges {
                    if edge_d(&corners, p, q) > s.front_tol {
                        if ratio >= so.jump_ratio() {
                            split[ax] = true;
                        } else if !jumps.contains(&(p, q)) {
                            jumps.push((p, q));
                        }
                    }
                }
            }
            if !(split[0] || split[1]) || out.reached_max_points {
                next.push(*r);
                if split[0] || split[1] {
                    out.unresolved += 1;
                }
                continue;
            }
            let am = if split[0] { gmean(ah, al) } else { f64::NAN };
            let bm = if split[1] { gmean(bh, bl) } else { f64::NAN };
            let new_c: Vec<(f64, f64)> = match split {
                [true, true] => vec![(am, bh), (am, bl), (ah, bm), (al, bm), (am, bm)],
                [true, false] => vec![(am, bh), (am, bl)],
                _ => vec![(ah, bm), (al, bm)],
            };
            let fresh: Vec<(f64, f64)> = new_c
                .into_iter()
                .filter(|&(a, b)| !corners.contains_key(&key(a, b)) && !pending.contains(&(a, b)))
                .collect();
            if fresh.len() > budget {
                out.reached_max_points = true;
                next.extend_from_slice(&rects[r_i..]);
                out.unresolved += rects.len() - r_i;
                break;
            }
            budget -= fresh.len();
            pending.extend(fresh);
            split_any = true;
            match split {
                [true, true] => next.extend([
                    [ah, am, bh, bm],
                    [ah, am, bm, bl],
                    [am, al, bh, bm],
                    [am, al, bm, bl],
                ]),
                [true, false] => next.extend([[ah, am, bh, bl], [am, al, bh, bl]]),
                _ => next.extend([[ah, al, bh, bm], [ah, al, bm, bl]]),
            }
        }
        rects = next;
        if !split_any {
            break;
        }
        let idx: Vec<usize> = (0..pending.len()).collect();
        let cs = &corners;
        let new: Vec<FrontPoint> = par_map(&idx, |&q| {
            let (a, b) = pending[q];
            let d = |p: &FrontPoint| {
                (p.lambda_hat_alpha.ln() - a.ln()).powi(2)
                    + (p.lambda_hat_beta.ln() - b.ln()).powi(2)
            };
            // nearest first (ties: the last key), as `min_by` over the reversed map
            let mut order: Vec<&FrontPoint> = cs.values().rev().collect();
            order.sort_by(|x, y| d(x).total_cmp(&d(y)));
            let near = order[0];
            // R107, refined mode: the next three nearest corners warm it too
            let more: Vec<&[f64]> = if s.refined {
                order[1..order.len().min(4)]
                    .iter()
                    .map(|p| &p.theta[..])
                    .collect()
            } else {
                Vec::new()
            };
            let mut p = solve_path_from(so, (a, b), &near.theta, &more, s);
            norm.set(&mut p);
            p
        });
        for (&(a, b), p) in pending.iter().zip(new) {
            corners.insert(key(a, b), p);
        }
        let added: Vec<Key> = pending.iter().map(|&(a, b)| key(a, b)).collect();
        settle(&mut corners, &added, &mut norm, &mut out.free);
        grown(budget);
        if out.reached_max_points {
            break;
        }
    }
    let keys: Vec<Key> = corners.keys().rev().copied().collect();
    let index_of = |k: &Key| 1 + keys.iter().position(|x| x == k).unwrap();
    let base = 1 + keys.len();
    let mut chains = Vec::new();
    // no fills in L1: a jump is unresolved
    if so.variation_kind() == Variation::L1 {
        out.unresolved += jumps.len();
        jumps.clear();
    }
    let mut fills: Vec<FrontPoint> = Vec::new();
    for (p, q) in jumps {
        let mut chain = vec![corners[&p].clone(), corners[&q].clone()];
        out.unresolved += refine_list(
            so,
            &mut chain,
            false,
            &norm,
            s,
            &mut budget,
            &mut out.reached_max_points,
            grown,
        );
        let m = chain.len() - 1;
        let start = base + fills.len();
        let mut c = vec![index_of(&p)];
        c.extend(start..start + m - 1);
        c.push(index_of(&q));
        chains.push(c);
        fills.extend(chain.drain(1..m));
    }
    out.points.extend(corners.into_values().rev());
    out.points.extend(fills);
    chains
}

/// The computed neighbours of each point (R66, ruling R80): along each chain (the 1-D list; a 2-D jump chain), and in 2-D for
/// a path point the nearest path points above and below in λ̂_α at its λ̂_β and in λ̂_β at its λ̂_α.
fn neighbours(points: &[FrontPoint], chains: &[Vec<usize>], two_d: bool) -> Vec<Vec<usize>> {
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); points.len()];
    let link = |a: usize, b: usize, nb: &mut Vec<Vec<usize>>| {
        if !nb[a].contains(&b) {
            nb[a].push(b);
        }
        if !nb[b].contains(&a) {
            nb[b].push(a);
        }
    };
    for c in chains {
        for w in c.windows(2) {
            link(w[0], w[1], &mut nb);
        }
    }
    if two_d {
        let path: Vec<usize> = (1..points.len())
            .filter(|&i| points[i].source == Source::Path)
            .collect();
        for &i in &path {
            let (a, b) = (points[i].lambda_hat_alpha, points[i].lambda_hat_beta);
            for axis in 0..2 {
                let (mut up, mut down): (Option<usize>, Option<usize>) = (None, None);
                for &j in &path {
                    let (pa, pb) = (points[j].lambda_hat_alpha, points[j].lambda_hat_beta);
                    let (same, v, me) = if axis == 0 {
                        (pb == b, pa, a)
                    } else {
                        (pa == a, pb, b)
                    };
                    if !same || j == i {
                        continue;
                    }
                    let val = |k: usize| {
                        if axis == 0 {
                            points[k].lambda_hat_alpha
                        } else {
                            points[k].lambda_hat_beta
                        }
                    };
                    if v > me && up.is_none_or(|u| v < val(u)) {
                        up = Some(j);
                    }
                    if v < me && down.is_none_or(|d| v > val(d)) {
                        down = Some(j);
                    }
                }
                for j in [up, down].into_iter().flatten() {
                    link(i, j, &mut nb);
                }
            }
        }
    }
    nb.iter_mut().for_each(|v| v.sort_unstable());
    nb
}

/// R107 (refined mode), the last pass over the front: every point but the static one is refined by projected Newton
/// at its λ with no stop but its own (the line search failing or `PN_MAXITER`), in parallel; kept when its pg is
/// lower and its Φ not above the point's by more than `TIGHTEN_PHI_REL`. Where the curvature is small SPG's stop
/// leaves Θ apart by up to tol/curvature (A14: 1e-4 in Θ, 5e-6 in v at λ̂_β ≈ 1e-5); these minima are isolated, and
/// the pass brings two runs to within 1e-12 of each other in Θ. u and v are left to the caller.
fn tighten(so: &SmoothObjective, pts: &mut [FrontPoint]) {
    // projected Newton does not apply to the L1 variation
    if so.variation_kind() == Variation::L1 {
        return;
    }
    let idx: Vec<usize> = (1..pts.len()).collect();
    let p0 = &*pts;
    let new: Vec<SmoothStart> = par_map(&idx, |&i| {
        let p = &p0[i];
        let lam = (p.lambda_alpha, p.lambda_beta);
        let never: &dyn Fn(&[f64]) -> f64 = &|_| 0.0;
        let mut sw = so.workspace();
        let r = crate::smooth::newton::refine(so, &p.theta, lam, Some(never), &mut sw);
        so.start_from(p.starts.len(), r, lam, &mut sw)
    });
    for (&i, st) in idx.iter().zip(new) {
        let p = &mut pts[i];
        let Some(old) = p.selected() else { continue };
        if !(st.pg < old.pg
            && st.value.phi <= old.value.phi + TIGHTEN_PHI_REL * old.value.phi.abs())
        {
            continue;
        }
        p.starts.push(st);
        let k = p.starts.len() - 1;
        let st = &p.starts[k];
        p.selected_start = Some(k);
        (p.eps_alpha, p.eps_beta) = (st.value.f_alpha, st.value.f_beta);
        (p.fit, p.f_alpha, p.f_beta) = (st.value.fit, st.value.f_alpha, st.value.f_beta);
        p.kkt_passed = st.kkt_passed;
        p.kkt_status = st.kkt_status;
        p.theta = st.theta.clone();
    }
}

/// `tighten` keeps a refinement whose Φ is above the point's by at most this share (rounding of Φ).
pub const TIGHTEN_PHI_REL: f64 = 1e-14;

/// Rounds of refinement and exchange in the refined mode's 1-D front (R107).
pub const EXCHANGE_ROUNDS: usize = 8;

/// R107 (refined mode): every point but the static one is re-solved at its λ from the Θ of each neighbour, in
/// parallel; the lowest Φ found replaces the point's solution when below its own by more than `SELECT_REL` (so
/// that the two minima of a non-convex stretch are settled by Φ, not by the side the point was reached from).
/// Then again for the neighbours of the points that changed, until none changes (each change lowers Φ by more
/// than `SELECT_REL`, so this ends). u and v are left to the caller. Returns the number of changes.
fn exchange(
    so: &SmoothObjective,
    s: &FrontSettings,
    pts: &mut [FrontPoint],
    nb: &[Vec<usize>],
    mut active: Vec<bool>,
) -> usize {
    let mut total = 0;
    loop {
        let changed = exchange_round(so, s, pts, nb, &active);
        let n = changed.iter().filter(|&&c| c).count();
        if n == 0 {
            return total;
        }
        total += n;
        active = vec![false; pts.len()];
        for (i, _) in changed.iter().enumerate().filter(|(_, &c)| c) {
            nb[i].iter().for_each(|&j| active[j] = true);
        }
    }
}

/// One round of `exchange` over the `active` points; which changed.
fn exchange_round(
    so: &SmoothObjective,
    s: &FrontSettings,
    pts: &mut [FrontPoint],
    nb: &[Vec<usize>],
    active: &[bool],
) -> Vec<bool> {
    let jobs: Vec<(usize, usize)> = (1..pts.len())
        .filter(|&i| active[i] && !so.l1_static((pts[i].lambda_hat_alpha, pts[i].lambda_hat_beta)))
        .flat_map(|i| nb[i].iter().filter(move |&&j| j != i).map(move |&j| (i, j)))
        .collect();
    let p0 = &*pts;
    let new: Vec<SmoothStart> = par_map(&jobs, |&(i, j)| {
        let p = &p0[i];
        let lam = (p.lambda_alpha, p.lambda_beta);
        let mu = so.mu_of(lam);
        let stop_at = |x: &[f64]| so.polish_stop(&mu, x);
        let mut sw = so.workspace();
        let r = solve_phi(
            so,
            &p0[j].theta,
            lam,
            s.max_iter,
            polished(so, &mu, s).then_some(&stop_at as &dyn Fn(&[f64]) -> f64),
            &mut sw,
        );
        so.start_from(p.starts.len(), r, lam, &mut sw)
    });
    let mut best: Vec<Option<SmoothStart>> = vec![None; pts.len()];
    for (&(i, _), st) in jobs.iter().zip(new) {
        if best[i].as_ref().is_none_or(|b| st.value.phi < b.value.phi) {
            best[i] = Some(st);
        }
    }
    let mut changed = vec![false; pts.len()];
    for (i, b) in best.into_iter().enumerate() {
        let Some(st) = b else { continue };
        let p = &mut pts[i];
        let Some(old) = p.selected() else { continue };
        if st.value.phi >= old.value.phi - SELECT_REL * old.value.phi.abs() {
            continue;
        }
        // `start_from` numbered it p.starts.len()
        p.starts.push(st);
        let k = p.starts.len() - 1;
        let st = &p.starts[k];
        p.selected_start = Some(k);
        (p.eps_alpha, p.eps_beta) = (st.value.f_alpha, st.value.f_beta);
        (p.fit, p.f_alpha, p.f_beta) = (st.value.fit, st.value.f_alpha, st.value.f_beta);
        p.kkt_passed = st.kkt_passed;
        p.kkt_status = st.kkt_status;
        p.theta = st.theta.clone();
        changed[i] = true;
    }
    changed
}

/// Spec §6 R66: re-solve every point dominated by a computed neighbour (lower F_fit, F_α and F_β no higher) and the
/// free end when any point fits better, each warm-started from the dominating point of lowest F_fit (ties: lower
/// index); the better solution by Φ at the point's λ is kept; u and v are recomputed (the free end is S2's
/// normaliser). Rounds over the current front, the re-solves of a round in parallel, until no point is dominated or
/// each dominated one has been re-solved twice; one Warning lists the points still dominated. Returns the number
/// of points whose solution changed.
fn resolve_dominated(
    so: &SmoothObjective,
    s: &FrontSettings,
    out: &mut Front,
    nb: &[Vec<usize>],
    free: usize,
) -> usize {
    let mut tries = vec![0usize; out.points.len()];
    let mut changed = vec![false; out.points.len()];
    let dominated = |pts: &[FrontPoint], i: usize| -> Option<usize> {
        let p = &pts[i];
        if so.l1_static((p.lambda_hat_alpha, p.lambda_hat_beta)) {
            return None;
        }
        let cand: Vec<usize> = if i == free {
            (1..pts.len()).filter(|&j| pts[j].fit < p.fit).collect()
        } else {
            nb[i]
                .iter()
                .copied()
                .filter(|&j| {
                    j != 0
                        && pts[j].fit < p.fit
                        && pts[j].f_alpha <= p.f_alpha
                        && pts[j].f_beta <= p.f_beta
                })
                .collect()
        };
        cand.into_iter()
            .min_by(|&a, &b| pts[a].fit.total_cmp(&pts[b].fit).then(a.cmp(&b)))
    };
    let mut round = 0;
    loop {
        let jobs: Vec<(usize, usize)> = (1..out.points.len())
            .filter(|&i| tries[i] < 2)
            .filter_map(|i| dominated(&out.points, i).map(|j| (i, j)))
            .collect();
        if round == 0 {
            out.dominated_before = jobs.len();
        }
        round += 1;
        if jobs.is_empty() {
            break;
        }
        let pts = &out.points;
        let new: Vec<SmoothStart> = par_map(&jobs, |&(i, j)| {
            let p = &pts[i];
            let lam = (p.lambda_alpha, p.lambda_beta);
            let mu = so.mu_of(lam);
            let stop_at = |x: &[f64]| so.polish_stop(&mu, x);
            let mut sw = so.workspace();
            let r = solve_phi(
                so,
                &pts[j].theta,
                lam,
                s.max_iter,
                polished(so, &mu, s).then_some(&stop_at as &dyn Fn(&[f64]) -> f64),
                &mut sw,
            );
            so.start_from(p.starts.len(), r, lam, &mut sw)
        });
        for (&(i, _), st) in jobs.iter().zip(new) {
            tries[i] += 1;
            let p = &mut out.points[i];
            let better = p.selected().is_none_or(|old| st.value.phi < old.value.phi);
            p.starts.push(st);
            if better {
                let k = p.starts.len() - 1;
                let st = &p.starts[k];
                p.selected_start = Some(k);
                (p.eps_alpha, p.eps_beta) = (st.value.f_alpha, st.value.f_beta);
                (p.fit, p.f_alpha, p.f_beta) = (st.value.fit, st.value.f_alpha, st.value.f_beta);
                p.kkt_passed = st.kkt_passed;
                p.kkt_status = st.kkt_status;
                p.theta = st.theta.clone();
                changed[i] = true;
            }
        }
        let fr = &out.points[free];
        let norm = Norm {
            f_free: fr.fit,
            f_static: out.f_static,
            fa_free: fr.f_alpha,
            fb_free: fr.f_beta,
        };
        out.free = (fr.fit, fr.f_alpha, fr.f_beta);
        out.points.iter_mut().skip(1).for_each(|p| norm.set(p));
    }
    let still: Vec<String> = (1..out.points.len())
        .filter(|&i| dominated(&out.points, i).is_some())
        .map(|i| {
            let p = &out.points[i];
            format!("({:e}, {:e})", p.lambda_hat_alpha, p.lambda_hat_beta)
        })
        .collect();
    if !still.is_empty() {
        out.warnings.push(Warning::new(
            "smooth_dominated_points",
            format!(
                "weight_time_mode = 'smooth': {} front point(s) still dominated by a neighbour after two re-solves \
                 (λ̂_α, λ̂_β): {}",
                still.len(),
                still.join(", ")
            ),
        ));
    }
    out.dominated = still.len();
    changed.iter().filter(|&&c| c).count()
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
            so.domain(), // L2 only: fills in L1 are bisection (phase 2)
            &x,
            crate::smooth::spg::Fns(
                |x: &[f64], g: Option<&mut [f64]>, sw: &mut SmoothWorkspace| {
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
                        l += if active[c] {
                            (w[c] * w[c] - m[c] * m[c]) / (2.0 * r[c])
                        } else {
                            m[c] * fc[c]
                        };
                    }
                    l
                },
                // S3: ΔL from ΔF_fit, ΔF_c and ψ(c) = (max(0, μ + ρc)² − μ²)/(2ρ) by ΔF_c·(u + u′)/2 where
                // u = μ + ρc and u′ = u + ρΔF_c are both > 0
                |x: &[f64], d: &[f64], sw: &mut SmoothWorkspace| {
                    let fc = so.f_comp(x);
                    let dv = so.delta(x, d, (0.0, 0.0), sw);
                    let dc: Vec<f64> = match so.vary() {
                        Vary::Alpha => vec![dv.f_alpha + dv.f_beta],
                        Vary::AlphaBeta => vec![dv.f_alpha, dv.f_beta],
                    };
                    let mut l = dv.fit;
                    for c in 0..k {
                        l += if active[c] {
                            let u = m[c] + r[c] * (fc[c] - eps[c]);
                            let u1 = u + r[c] * dc[c];
                            if u > 0.0 && u1 > 0.0 {
                                dc[c] * (0.5 * (u + u1))
                            } else if u <= 0.0 && u1 <= 0.0 {
                                0.0
                            } else {
                                (u1.max(0.0) * u1.max(0.0) - u.max(0.0) * u.max(0.0)) / (2.0 * r[c])
                            }
                        } else {
                            m[c] * dc[c]
                        };
                    }
                    l
                },
            ),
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
    let floor = so.pg_floor(&x, lam);
    (st.pg, st.pg_tol, st.pg_floor, st.kkt_passed) = (pg, tol, floor, pg <= tol.max(floor));
    st.kkt_status = so.kkt_status(&x, lam, pg, tol, floor, sw);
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
            self.so.variation(
                x,
                self.so.comp_weight(c, 1.0 / e),
                Some(&mut rows[k * n..(k + 1) * n]),
            );
        }
        Ok(DenseMatrix::from_row_slice(self.comps.len(), n, &rows))
    }
}

/// The Chebyshev fit of R90: μ minimising ‖a + Σ_k μ_k b_k‖∞, and that ∞-norm (computed from μ). The linear
/// programme min t s.t. −t ≤ aᵢ + Σ_k μ_k b_kᵢ ≤ t is solved exactly through its dual, max −Σᵢ aᵢ(uᵢ − vᵢ) s.t.
/// Σᵢ b_kᵢ(uᵢ − vᵢ) = 0 (each k), Σᵢ(uᵢ + vᵢ) = 1, u, v ≥ 0: a simplex on its m + 1 rows (two phases, Dantzig's rule
/// with Bland's after many pivots), (μ, t) its simplex multipliers. a and each b_k are scaled by their ∞-norms first.
/// A column of zeros gets μ_k = 0 (not determined).
#[allow(clippy::needless_range_loop)] // the simplex reads clearest with row and column indices
pub fn chebyshev(a: &[f64], cols: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let n = a.len();
    let inf = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let resid = |mu: &[f64]| {
        (0..n)
            .map(|i| (a[i] + cols.iter().zip(mu).map(|(b, m)| m * b[i]).sum::<f64>()).abs())
            .fold(0.0f64, f64::max)
    };
    let mut mu = vec![0.0; cols.len()];
    let sa = inf(a);
    let keep: Vec<usize> = (0..cols.len()).filter(|&k| inf(&cols[k]) > 0.0).collect();
    if sa == 0.0 || keep.is_empty() || n == 0 {
        return (mu.clone(), resid(&mu));
    }
    let sb: Vec<f64> = keep.iter().map(|&k| inf(&cols[k])).collect();
    let m = keep.len();
    let r = m + 1;
    let nc = 2 * n;
    // column j: i = j / 2, s = +1 (u) or −1 (v)
    let column = |j: usize| -> Vec<f64> {
        let (i, s) = (j / 2, if j.is_multiple_of(2) { 1.0 } else { -1.0 });
        let mut c: Vec<f64> = keep
            .iter()
            .zip(&sb)
            .map(|(&k, &bk)| s * cols[k][i] / bk)
            .collect();
        c.push(1.0);
        c
    };
    let cost =
        |j: usize| -> f64 { -(if j.is_multiple_of(2) { 1.0 } else { -1.0 }) * a[j / 2] / sa };
    let tol = 1e-13;
    // basis: indices < nc real, nc + p artificial of row p
    let mut basis: Vec<usize> = (0..r).map(|p| nc + p).collect();
    let mut binv = vec![vec![0.0; r]; r];
    for (p, row) in binv.iter_mut().enumerate() {
        row[p] = 1.0;
    }
    let mut xb = vec![0.0; r];
    xb[m] = 1.0;
    let mut in_basis = vec![false; nc];
    let pivot = |binv: &mut Vec<Vec<f64>>, xb: &mut Vec<f64>, w: &[f64], p: usize| {
        let wp = w[p];
        for q in 0..r {
            binv[p][q] /= wp;
        }
        xb[p] /= wp;
        for row in 0..r {
            if row != p && w[row] != 0.0 {
                let f = w[row];
                for q in 0..r {
                    binv[row][q] -= f * binv[p][q];
                }
                xb[row] -= f * xb[p];
            }
        }
    };
    let apply = |binv: &[Vec<f64>], c: &[f64]| -> Vec<f64> {
        (0..r)
            .map(|p| (0..r).map(|q| binv[p][q] * c[q]).sum())
            .collect()
    };
    for phase in 0..2 {
        let cb = |j: usize| -> f64 {
            if j >= nc {
                if phase == 0 {
                    -1.0
                } else {
                    0.0
                }
            } else if phase == 0 {
                0.0
            } else {
                cost(j)
            }
        };
        let mut it = 0usize;
        loop {
            it += 1;
            let y: Vec<f64> = (0..r)
                .map(|q| (0..r).map(|p| cb(basis[p]) * binv[p][q]).sum())
                .collect();
            let bland = it > 20 * (nc + r);
            let mut enter = None;
            let mut best = tol;
            for j in 0..nc {
                if in_basis[j] {
                    continue;
                }
                let c = column(j);
                let d = cb(j) - (0..r).map(|q| y[q] * c[q]).sum::<f64>();
                if d > best {
                    enter = Some(j);
                    if bland {
                        break;
                    }
                    best = d;
                }
            }
            let Some(j) = enter else { break };
            let w = apply(&binv, &column(j));
            let mut leave: Option<(usize, f64)> = None;
            for p in 0..r {
                // a basic artificial at 0 in phase 2 leaves first (ratio 0, either sign)
                let art0 = phase == 1 && basis[p] >= nc && w[p].abs() > tol;
                if w[p] > tol || art0 {
                    let ratio = if art0 { 0.0 } else { xb[p] / w[p] };
                    let better = match leave {
                        None => true,
                        Some((q, rq)) => ratio < rq || (ratio == rq && basis[p] < basis[q]),
                    };
                    if better {
                        leave = Some((p, ratio));
                    }
                }
            }
            let Some((p, _)) = leave else { break };
            if basis[p] < nc {
                in_basis[basis[p]] = false;
            }
            pivot(&mut binv, &mut xb, &w, p);
            basis[p] = j;
            in_basis[j] = true;
        }
        if phase == 0 {
            // drive the artificials still basic (at 0) out where a real column allows it
            for p in 0..r {
                if basis[p] < nc {
                    continue;
                }
                if let Some(j) =
                    (0..nc).find(|&j| !in_basis[j] && apply(&binv, &column(j))[p].abs() > tol)
                {
                    let w = apply(&binv, &column(j));
                    pivot(&mut binv, &mut xb, &w, p);
                    basis[p] = j;
                    in_basis[j] = true;
                }
            }
        } else {
            let y: Vec<f64> = (0..r)
                .map(|q| (0..r).map(|p| cb(basis[p]) * binv[p][q]).sum())
                .collect();
            for (t, &k) in keep.iter().enumerate() {
                mu[k] = y[t] * sa / sb[t];
            }
        }
    }
    let res = resid(&mu);
    (mu, res)
}

/// The multipliers of the components `comps` at x from the point itself (R86, R90, spec §6 S2): the Chebyshev fit of
/// P_N(∇F_fit + c·ξ + Σ_c μ_c∇F_c) = 0 on the refinement's free set (`newton::free_set`; N the null space of the
/// block sums there; components not in `comps` at their λ), `chebyshev`. The μ and the residual ‖·‖∞.
pub fn point_multipliers(
    so: &SmoothObjective,
    x: &[f64],
    lam: (f64, f64),
    comps: &[usize],
) -> (Vec<f64>, f64) {
    let n = x.len();
    let mut sw = so.workspace();
    let (free, xi) = crate::smooth::newton::free_set(so, x, lam, &mut sw);
    let c = so.domain().l1_weights();
    let mut pf = vec![0.0; n];
    so.eval(x, (0.0, 0.0), Some(&mut pf), &mut sw);
    for i in 0..n {
        pf[i] += c[i] * xi[i];
    }
    let lam_c = so.mu_of(lam);
    let mut cols = Vec::new();
    for (k, &lk) in lam_c.iter().enumerate() {
        let w = if comps.contains(&k) { 1.0 } else { lk };
        let mut g = vec![0.0; n];
        so.variation(x, so.comp_weight(k, w), Some(&mut g));
        if comps.contains(&k) {
            cols.push(g);
        } else {
            pf.iter_mut().zip(&g).for_each(|(a, b)| *a += b);
        }
    }
    let proj = |v: &mut [f64]| {
        for i in 0..n {
            if !free[i] {
                v[i] = 0.0;
            }
        }
        for b in so.blocks() {
            let f: Vec<usize> = b.idx.iter().copied().filter(|&i| free[i]).collect();
            if f.is_empty() {
                continue;
            }
            let m = f.iter().map(|&i| v[i]).sum::<f64>() / f.len() as f64;
            for &i in &f {
                v[i] -= m;
            }
        }
    };
    proj(&mut pf);
    cols.iter_mut().for_each(|g| proj(g));
    // the residual on the free set only (the projection is 0 off it)
    let idx: Vec<usize> = (0..n).filter(|&i| free[i]).collect();
    let a: Vec<f64> = idx.iter().map(|&i| pf[i]).collect();
    let b: Vec<Vec<f64>> = cols
        .iter()
        .map(|g| idx.iter().map(|&i| g[i]).collect())
        .collect();
    chebyshev(&a, &b)
}

/// Spec §6 S2: A9's check of a front point. The multipliers of the live components (`SmoothObjective::live`) come
/// from the point (`point_multipliers`, R86) and are compared with the point's λ_c; the residual must be within
/// max(SPG_PG_TOL·max(S, ‖∇Φ‖∞), PG_FLOOR). Basin SLSQP on min F_fit s.t. F_c ≤ ε_c (ε_c = F_c at the point), sum
/// and bound constraints, from the point, confirms it: it must not lower F_fit by more than its accuracy nor move θ
/// by more than 1e-6·max(1, ‖θ‖∞); its multipliers are reported beside. `None` for the λ = ∞ point, a point with
/// every ε_c = 0, or more than `polish_max_vars` variables.
pub fn polish(so: &SmoothObjective, p: &FrontPoint, s: &FrontSettings) -> Option<Polish> {
    let n = p.theta.len();
    let fc = so.f_comp(&p.theta);
    let live = so.live(&p.theta);
    let comps: Vec<usize> = (0..fc.len()).filter(|&c| live[c]).collect();
    // the ε form of the polish needs a smooth F (not L1's)
    if so.variation_kind() == Variation::L1
        || !p.lambda_alpha.is_finite()
        || n > s.polish_max_vars
        || comps.is_empty()
    {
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
    let lam = (p.lambda_alpha, p.lambda_beta);
    let (mu_point, residual) = point_multipliers(so, &p.theta, lam, &comps);
    let mut sw = so.workspace();
    let residual_tol = so
        .kkt(&p.theta, lam, &mut sw)
        .1
        .max(so.pg_floor(&p.theta, lam));
    let multipliers: Vec<Multiplier> = comps
        .iter()
        .enumerate()
        .map(|(k, &c)| {
            let mu_slsqp = raw
                .and_then(|m| m.get(k).copied())
                .map_or(f64::NAN, |m| m * f0 / eps[k]);
            let mu = mu_point[k];
            let lam = lam_c[c];
            let rel_err = (mu - lam).abs() / lam;
            Multiplier {
                component: c,
                eps: eps[k],
                lambda: lam,
                mu,
                mu_slsqp,
                rel_err,
                passed: rel_err <= POLISH_MU_REL,
            }
        })
        .collect();
    let value = so.eval(&theta, lam, None, &mut sw);
    let fit_drop = p.fit - value.fit;
    let fit_drop_tol = s.polish_accuracy * f0;
    let inf = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0f64, |a, b| a.max(b.abs()));
    let theta_move = inf(&mut theta.iter().zip(&p.theta).map(|(a, b)| a - b));
    let theta_move_tol = 1e-6 * inf(&mut p.theta.iter().copied()).max(1.0);
    let confirmed = fit_drop <= fit_drop_tol && theta_move <= theta_move_tol;
    Some(Polish {
        value,
        converged,
        message: format!("{:?}", r.report.termination),
        nit: r.report.iteration,
        passed: multipliers.iter().all(|m| m.passed) && residual <= residual_tol && confirmed,
        multipliers,
        residual,
        residual_tol,
        fit_drop,
        fit_drop_tol,
        theta_move,
        theta_move_tol,
        confirmed,
        theta,
    })
}
