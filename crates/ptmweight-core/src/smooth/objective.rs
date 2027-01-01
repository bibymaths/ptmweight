//! The smooth-mode objective Φ_λ = F_fit + λ_α F_α + λ_β F_β (spec §3, §6) and its analytic gradient.
//!
//! **F_fit (ruling R30):** the static data term with ŷ(·, t) from θ(t) (same ρ, time weights, normaliser), the
//! derivative penalty on ŷ as in static mode, and each penalty on θ (uniform α, uniform β, KinOpt's α prior, TFOpt's β
//! regularisation) averaged over t, (1/T) Σₜ P(θ(t)). Then F_fit(θ tiled over t) = F_static(θ): every term is the
//! static term bit for bit, as the mean over t is taken as P(θ(t₀)) + Σₜ (P(θ(t)) − P(θ(t₀))) / T, exact when the
//! P(θ(t)) are equal.
//!
//! **Θ layout (parameter-major):** for every parameter of the static layout (R5: α of the edges in target order, b
//! per target, then the β of the regulators with several components), its T values in time order, Θ[p·T + m]. With
//! `weight_time_vary = "alpha"` β is shared over t and stored once per parameter after the α/b rows. Reason: each
//! weight is then a series laid out like the data rows the kernels read (one copy into a padded row), the static
//! solution tiles by repeating each entry, and F_α, F_β are differences within contiguous rows.
//!
//! **`weight_time_variation = "l1"` (R108):** F_α = Σ|Δθ|/Δτ (b included), F_β likewise. It is nonsmooth, so it is
//! no part of the gradient: `eval` and `delta` still report Φ with λF (they are SPG's merit, which is the composite
//! f + h, the line search's ΔΦ included), ∇f is F_fit's alone, and `domain_for(λ)` puts λF into the domain's h
//! and prox (`smooth::tv`). SPG uses h only in its linearised decrease Δ, so nothing is counted twice.
//!
//! The gradient this module returns is that of the smooth part of Φ: with TFOpt's loss 5 the L1 term s·λ₁ Σ|β| is
//! left to the proximal step (`l1_weights` gives its weight per entry of Θ); its value is in F_fit.
use crate::config::{FitMode, WeightTimeConfig};
use crate::kernels::ops;
use crate::objective::{Objective, Terms, Workspace};
use crate::smooth::project::{check_block, prox_project_with, prox_shift, Scratch};
use crate::smooth::spg::SPG_PG_TOL;
use crate::smooth::tv::{prox_tv, tv1d, tv_value, TvRows, TvState};
use crate::solve::Geometry;
use std::borrow::Cow;
use std::cell::RefCell;

/// The TV prox stops at √(2·gap) ≤ TV_TOL_REL·SPG_PG_TOL·max(1, S): 1e-3 of the floor of SPG's own tolerance
/// (`docs/l1-variation.md`); revisited in phase 2.
const TV_TOL_REL: f64 = 1e-3;
/// Iteration cap of one TV prox.
const TV_MAXITER: usize = 100_000;

/// `weight_time_variation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variation {
    /// Σ (Δθ/Δτ)², in the gradient.
    L2,
    /// Σ |Δθ|/Δτ, in the proximal step.
    L1,
}

/// `weight_time_vary`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vary {
    /// α(t), b(t); β shared over t.
    Alpha,
    /// α(t), b(t), β(t).
    AlphaBeta,
}

/// One projection block of Θ: its entries sum to 1 within [lo, hi]; `c` is the L1 weight of each entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// The entries of Θ in the block.
    pub idx: Vec<usize>,
    /// Lower bound of each entry.
    pub lo: f64,
    /// Upper bound of each entry.
    pub hi: f64,
    /// The L1 weight of each entry (TFOpt loss 5's β term; 0 otherwise).
    pub c: f64,
    /// A block of the common-shift step (`smooth::shift`) instead of lo, hi, Σ = 1 and c|x|.
    pub coord: Option<Coord>,
}

/// The common-shift block of one time-varying group: Σd = `sum` (0), per-coordinate bounds, and the L1 term
/// c Σᵢ Σₜ |dᵢ − kinksᵢₜ| (kinksᵢₜ = −θᵢ(t), row-major; empty when c = 0).
#[derive(Debug, Clone, PartialEq)]
pub struct Coord {
    /// Lower bound of each shift coordinate.
    pub lo: Vec<f64>,
    /// Upper bound of each shift coordinate.
    pub hi: Vec<f64>,
    /// The sum of the shift (0).
    pub sum: f64,
    /// The kinks −θᵢ(t) of the L1 term, row-major.
    pub kinks: Vec<f64>,
}

/// The parts of Φ at a point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothValue {
    /// F_fit + λ_α F_α + λ_β F_β: the smooth part of Φ (the nonsmooth part h is not included).
    pub phi: f64,
    /// F_fit: the loss and the penalties, summed over t.
    pub fit: f64,
    /// F_α.
    pub f_alpha: f64,
    /// F_β.
    pub f_beta: f64,
}

/// The smooth-mode objective of one layer.
#[derive(Debug, Clone)]
pub struct SmoothObjective {
    obj: Objective,
    vary: Vary,
    kind: Variation,
    tau: Vec<f64>,
    dtau: Vec<f64>,
    n_alpha: usize,
    n_beta: usize,
    domain: Domain,
    scales: Option<crate::smooth::scale::Scales>,
    /// The static problem's sum groups and bounds (the refined static solve, R107).
    geometry: Geometry,
}

/// A feasible set of sum-to-1 blocks with bounds and an L1 weight per entry (Θ's: `SmoothObjective::domain`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Domain {
    /// S of spec §6 S4 in SPG_PG_TOL = 1e-9·max(S, ‖∇Φ‖∞) (1 until the scales are set).
    pub(crate) scale: f64,
    blocks: Vec<Block>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    l1: Vec<f64>,
    /// The L1 variation at one λ (`SmoothObjective::domain_for`): the rows' factors are their λ.
    tv: Option<TvRows>,
    /// The L1 prox's groups (R113), with `tv`.
    split: Option<TvSplit>,
}

/// The entries of an L1 domain in groups no block or variation row ties to another (R113), each solved on its own in
/// `Domain::prox`: blocks of no row, or of one weight (Σ = 1 pins it at 1, so the rows through it vary by 0), by
/// the block projection; two rows p, q whose blocks are {p_m, q_m} (c = 0, one box) exactly, as y_q = 1 − y_p
/// reduces the prox to ½Σ(y − u)² + Σ ½(w_p + w_q)|Δy| on y_p ∈ [max(lo, 1 − hi), min(hi, 1 − lo)] with
/// u = ½(v_p − v_q + 1): `tv1d`, then the box (the prox of a 1-D variation plus one box on every entry is the box
/// after the variation's prox); the rest by Chambolle–Pock on their rows and blocks.
#[derive(Debug, Clone, Default, PartialEq)]
struct TvSplit {
    free: Vec<usize>,
    pairs: Vec<TvPair>,
    /// The rows and blocks left to Chambolle–Pock (None: none).
    hard: Option<(TvRows, Vec<usize>)>,
}

#[derive(Debug, Clone, PartialEq)]
struct TvPair {
    /// First index and factor of each row.
    p: (usize, f64),
    q: (usize, f64),
    /// The box of y_p.
    lo: f64,
    hi: f64,
    /// The block at each time.
    blocks: Vec<usize>,
}

impl TvSplit {
    fn new(blocks: &[Block], tv: &TvRows, n: usize) -> TvSplit {
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let mut join = |a: usize, b: usize| {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
            }
        };
        for b in blocks {
            for w in b.idx.windows(2) {
                join(w[0], w[1]);
            }
        }
        for &(i, _) in &tv.rows {
            for m in 1..tv.t {
                join(i, i + m);
            }
        }
        // per group (by its root, in order of first appearance): its rows and blocks
        let mut groups: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::new();
        let mut slot = std::collections::HashMap::new();
        let mut group = |root: usize, groups: &mut Vec<(usize, Vec<usize>, Vec<usize>)>| {
            *slot.entry(root).or_insert_with(|| {
                groups.push((root, Vec::new(), Vec::new()));
                groups.len() - 1
            })
        };
        for (k, b) in blocks.iter().enumerate() {
            let g = group(find(&mut parent, b.idx[0]), &mut groups);
            groups[g].2.push(k);
        }
        for (r, &(i, _)) in tv.rows.iter().enumerate() {
            let g = group(find(&mut parent, i), &mut groups);
            groups[g].1.push(r);
        }
        let mut split = TvSplit::default();
        let (mut hard_rows, mut hard_blocks) = (Vec::new(), Vec::new());
        for (_, rows, bl) in groups {
            let pinned = bl
                .iter()
                .all(|&k| blocks[k].idx.len() == 1 && blocks[k].coord.is_none());
            if rows.is_empty() || pinned {
                split.free.extend(bl);
            } else if let Some(pair) = TvPair::of(blocks, tv, &rows, &bl) {
                split.pairs.push(pair);
            } else {
                hard_rows.extend(rows.iter().map(|&r| tv.rows[r]));
                hard_blocks.extend(bl);
            }
        }
        if !hard_rows.is_empty() {
            let rows = TvRows {
                t: tv.t,
                inv_dtau: tv.inv_dtau.clone(),
                rows: hard_rows,
            };
            split.hard = Some((rows, hard_blocks));
        }
        split
    }
}

impl TvPair {
    /// The pair of `rows` if their blocks `bl` are {p_m, q_m}, one at each time, with c = 0 and one box.
    fn of(blocks: &[Block], tv: &TvRows, rows: &[usize], bl: &[usize]) -> Option<TvPair> {
        let ([rp, rq], t) = (rows, tv.t) else {
            return None;
        };
        let (p, q) = (tv.rows[*rp], tv.rows[*rq]);
        let b0 = &blocks[*bl.first()?];
        let mut at = vec![usize::MAX; t];
        for &k in bl {
            let b = &blocks[k];
            if b.coord.is_some() || b.c != 0.0 || b.idx.len() != 2 || b.lo != b0.lo || b.hi != b0.hi
            {
                return None;
            }
            let m = b
                .idx
                .iter()
                .map(|&i| i.wrapping_sub(p.0))
                .find(|&m| m < t)?;
            let mut want = [p.0 + m, q.0 + m];
            let mut have = [b.idx[0], b.idx[1]];
            want.sort_unstable();
            have.sort_unstable();
            if want != have || at[m] != usize::MAX {
                return None;
            }
            at[m] = k;
        }
        if at.contains(&usize::MAX) {
            return None;
        }
        Some(TvPair {
            p,
            q,
            lo: b0.lo.max(1.0 - b0.hi),
            hi: b0.hi.min(1.0 - b0.lo),
            blocks: at,
        })
    }
}

/// Scratch space of one evaluation; one per thread.
#[derive(Debug, Clone)]
pub struct SmoothWorkspace {
    ws: Workspace,
    alpha: Vec<f64>,
    b: Vec<f64>,
    beta: Vec<f64>,
    ga: Vec<f64>,
    gb: Vec<f64>,
    gc: Vec<f64>,
    th: Vec<f64>,
    gt: Vec<f64>,
    /// S3: the step's rows (Δα, Δb, Δβ), α + Δα, ΔA, the two parts of Δz, Δŷ, the step at one t.
    dalpha: Vec<f64>,
    db: Vec<f64>,
    dbeta: Vec<f64>,
    alpha1: Vec<f64>,
    da: Vec<f64>,
    dz: Vec<f64>,
    dz2: Vec<f64>,
    dyhat: Vec<f64>,
    dth: Vec<f64>,
    pub(crate) vbuf: Vec<f64>,
    pub(crate) xbuf: Vec<f64>,
    pub(crate) scratch: Scratch,
    /// The TV prox's dual warm start, one for SPG's steps and one for its stop test (step 1), so that neither
    /// disturbs the other; `spg_tol` clears both, so a solve depends only on its inputs.
    pub(crate) tv_state: TvState,
    pub(crate) tv_test: TvState,
}

/// The time coordinate τ of `weight_time_metric`: `log1p` τ = ln(1 + t/t₁), t₁ the smallest positive difference
/// from the first time (spec §6 S5: a change of time unit or a scaling of the design leaves τ unchanged); `linear`
/// τ = t. Times increase (checked by the caller); with no positive difference t₁ = 1.
pub fn time_coordinate(times: &[f64], metric: &str) -> Vec<f64> {
    if metric == "linear" {
        return times.to_vec();
    }
    let t1 = times
        .iter()
        .map(|&t| t - times[0])
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    let t1 = if t1.is_finite() { t1 } else { 1.0 };
    times.iter().map(|&t| libm::log1p(t / t1)).collect()
}

impl SmoothObjective {
    /// The smooth objective over the static objective and geometry of a fit. Refused with fewer than 4 time
    /// points, times that do not increase, or a block that cannot sum to 1 within its bounds.
    pub fn new(obj: Objective, geometry: &Geometry, wt: &WeightTimeConfig) -> Result<Self, String> {
        let l = obj.layer();
        let t = l.t;
        if t < 4 {
            return Err(format!(
                "weight_time_mode = 'smooth' needs at least 4 time points, got {t}"
            ));
        }
        if wt.mode != FitMode::Smooth {
            return Err("the smooth objective needs weight_time_mode = 'smooth'".into());
        }
        let vary = if wt.vary == "alpha_beta" {
            Vary::AlphaBeta
        } else {
            Vary::Alpha
        };
        let tau = time_coordinate(&l.times, &wt.metric);
        let mut s = Self::with_tau(obj, geometry, vary, tau)?;
        if wt.variation == "l1" {
            s.kind = Variation::L1;
        }
        Ok(s)
    }

    /// The cross-validation fold without time index `m` (spec §6 Selection): the static objective rebuilt on the
    /// layer without that time (its normaliser and penalties from the kept data, the same settings and kernel), τ
    /// the full design's without τₘ (so S5's t₁ does not move), the same blocks and bounds. Scales are not set.
    pub fn fold(&self, m: usize, geometry: &Geometry) -> Result<Self, String> {
        let layer = self.obj.layer().without_time(m);
        let obj = Objective::new(layer, self.obj.settings().clone())
            .map_err(|e| format!("cross-validation without time {m}: {e}"))?
            .with_kernel(self.obj.kernel());
        let mut tau = self.tau.clone();
        tau.remove(m);
        let mut s = Self::with_tau(obj, geometry, self.vary, tau)?;
        s.kind = self.kind;
        Ok(s)
    }

    fn with_tau(
        obj: Objective,
        geometry: &Geometry,
        vary: Vary,
        tau: Vec<f64>,
    ) -> Result<Self, String> {
        let l = obj.layer();
        let t = l.t;
        let dtau: Vec<f64> = tau.windows(2).map(|p| p[1] - p[0]).collect();
        if dtau.iter().any(|d| !(d.is_finite() && *d > 0.0)) {
            return Err("weight_time_mode = 'smooth' needs increasing time points".into());
        }
        let (n_alpha, n_beta) = (l.n_alpha(), l.n_params() - l.n_alpha());
        let mut s = SmoothObjective {
            vary,
            kind: Variation::L2,
            tau,
            dtau,
            n_alpha,
            n_beta,
            domain: Domain::default(),
            scales: None,
            geometry: geometry.clone(),
            obj,
        };
        let n = s.n_vars();
        let (mut lower, mut upper, mut l1) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let c_beta = s.obj.l1_weight()
            / match vary {
                Vary::AlphaBeta => t as f64,
                Vary::Alpha => 1.0,
            };
        let mut blocks = Vec::new();
        for (idx, target) in &geometry.groups {
            debug_assert_eq!(*target, 1.0);
            let (lo, hi) = (geometry.lower[idx[0]], geometry.upper[idx[0]]);
            if idx
                .iter()
                .any(|&i| geometry.lower[i] != lo || geometry.upper[i] != hi)
            {
                return Err("smooth mode needs the same bounds within a sum group".into());
            }
            check_block(idx.len(), lo, hi)?;
            let is_beta = idx[0] >= n_alpha;
            let c = if is_beta { c_beta } else { 0.0 };
            let times: Vec<Option<usize>> = if is_beta && vary == Vary::Alpha {
                vec![None]
            } else {
                (0..t).map(Some).collect()
            };
            for m in times {
                let bidx: Vec<usize> = idx.iter().map(|&p| s.index(p, m)).collect();
                for &i in &bidx {
                    (lower[i], upper[i], l1[i]) = (lo, hi, c);
                }
                blocks.push(Block {
                    idx: bidx,
                    lo,
                    hi,
                    c,
                    coord: None,
                });
            }
        }
        s.domain = Domain {
            scale: 1.0,
            blocks,
            lower,
            upper,
            l1,
            tv: None,
            split: None,
        };
        Ok(s)
    }

    /// Set the problem's scales (S1, S4): S enters SPG_PG_TOL from here on.
    pub fn set_scales(&mut self, sc: crate::smooth::scale::Scales) {
        self.domain.scale = sc.s;
        self.scales = Some(sc);
    }

    /// The scales (S1, S4), once computed.
    pub fn scales(&self) -> Option<&crate::smooth::scale::Scales> {
        self.scales.as_ref()
    }

    /// Δτₘ = τₘ₊₁ − τₘ.
    pub fn dtau(&self) -> &[f64] {
        &self.dtau
    }

    /// Whether entry i of Θ is a β shared over t (vary = alpha).
    pub fn is_shared(&self, i: usize) -> bool {
        self.vary == Vary::Alpha && i >= self.n_alpha * self.n_times()
    }

    /// The static problem's sum groups and bounds.
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// The static objective the fit term is built on.
    pub fn objective(&self) -> &Objective {
        &self.obj
    }

    /// Which weights vary over time.
    pub fn vary(&self) -> Vary {
        self.vary
    }

    /// τ at the used times.
    pub fn tau(&self) -> &[f64] {
        &self.tau
    }

    /// The number of time points.
    pub fn n_times(&self) -> usize {
        self.obj.layer().t
    }

    /// Length of Θ.
    pub fn n_vars(&self) -> usize {
        let t = self.n_times();
        self.n_alpha * t
            + self.n_beta
                * match self.vary {
                    Vary::AlphaBeta => t,
                    Vary::Alpha => 1,
                }
    }

    /// The entry of Θ that holds static parameter `p` at time index `m` (`None`: a shared β).
    pub fn index(&self, p: usize, m: Option<usize>) -> usize {
        let t = self.n_times();
        if p < self.n_alpha {
            p * t + m.expect("α and b vary over t")
        } else {
            let q = p - self.n_alpha;
            match self.vary {
                Vary::AlphaBeta => self.n_alpha * t + q * t + m.expect("β varies over t"),
                Vary::Alpha => self.n_alpha * t + q,
            }
        }
    }

    /// The entry of Θ that holds static parameter `p` at time index `m` (a shared β: its one entry).
    pub fn index_at(&self, p: usize, m: usize) -> usize {
        self.at(p, m)
    }

    fn at(&self, p: usize, m: usize) -> usize {
        if p >= self.n_alpha && self.vary == Vary::Alpha {
            self.index(p, None)
        } else {
            self.index(p, Some(m))
        }
    }

    /// θ (static layout) tiled over t.
    pub fn tile(&self, theta: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; self.n_vars()];
        for (p, &v) in theta.iter().enumerate() {
            for m in 0..self.n_times() {
                x[self.at(p, m)] = v;
            }
        }
        x
    }

    /// θ(t_m) in the static layout.
    pub fn theta_at(&self, x: &[f64], m: usize, out: &mut [f64]) {
        for (p, o) in out.iter_mut().enumerate() {
            *o = x[self.at(p, m)];
        }
    }

    /// L2 or L1 variation.
    pub fn variation_kind(&self) -> Variation {
        self.kind
    }

    /// The domain of the solve of Φ_λ: `domain` in L2; in L1 with the rows of λ_α F_α + λ_β F_β added to h and
    /// prox (rows with λ = 0 are left out; a shared β has no row).
    pub fn domain_for(&self, lam: (f64, f64)) -> Cow<'_, Domain> {
        if self.kind == Variation::L2 {
            return Cow::Borrowed(&self.domain);
        }
        let t = self.n_times();
        let n_beta = match self.vary {
            Vary::AlphaBeta => self.n_beta,
            Vary::Alpha => 0,
        };
        let rows: Vec<(usize, f64)> = (0..self.n_alpha + n_beta)
            .map(|p| (p * t, if p < self.n_alpha { lam.0 } else { lam.1 }))
            .filter(|&(_, l)| l > 0.0)
            .collect();
        if rows.is_empty() {
            return Cow::Borrowed(&self.domain);
        }
        let mut d = self.domain.clone();
        let tv = TvRows {
            t,
            inv_dtau: self.dtau.iter().map(|v| 1.0 / v).collect(),
            rows,
        };
        d.split = Some(TvSplit::new(&d.blocks, &tv, d.lower.len()));
        d.tv = Some(tv);
        Cow::Owned(d)
    }

    /// Θ's feasible set: α ∪ {b} per target and t; β per regulator and t, or once when shared.
    pub fn domain(&self) -> &Domain {
        &self.domain
    }

    /// The projection blocks of Θ.
    pub fn blocks(&self) -> &[Block] {
        &self.domain.blocks
    }

    /// The lower bound of each entry of Θ.
    pub fn lower(&self) -> &[f64] {
        &self.domain.lower
    }

    /// The upper bound of each entry of Θ.
    pub fn upper(&self) -> &[f64] {
        &self.domain.upper
    }

    /// The L1 weight of each entry of Θ (TFOpt loss 5: s·λ₁ on β, divided by T when β varies; else 0).
    pub fn l1_weights(&self) -> &[f64] {
        &self.domain.l1
    }

    /// The nonsmooth part of Φ at x: the L1 terms c|x| and, in L1 variation, the total variation.
    pub fn h(&self, x: &[f64]) -> f64 {
        self.domain.h(x)
    }

    /// The proximal step of h with the constraints: `out` = argmin ½‖x − v‖² + step·h(x) over the feasible set.
    pub fn prox(&self, v: &[f64], step: f64, out: &mut [f64], ws: &mut SmoothWorkspace) {
        self.domain.prox(v, step, out, ws)
    }

    /// A workspace sized for this objective (one per thread).
    pub fn workspace(&self) -> SmoothWorkspace {
        let l = self.obj.layer();
        let (tp, t) = (l.tp, l.t);
        let (ne, nt, nc) = (l.edge_reg.len(), l.n_targets(), l.component_names.len());
        let mut beta = vec![0.0; nc * tp];
        for j in 0..l.regulators.len() {
            let c0 = l.comp_ptr[j];
            if l.comp_ptr[j + 1] - c0 == 1 {
                beta[c0 * tp..c0 * tp + t].fill(1.0);
            }
        }
        let ws = self.obj.workspace();
        let (na, nz) = (ws.a.len(), ws.z.len());
        SmoothWorkspace {
            ws,
            dalpha: vec![0.0; ne * tp],
            db: vec![0.0; nt * tp],
            dbeta: vec![0.0; nc * tp],
            alpha1: vec![0.0; ne * tp],
            da: vec![0.0; na],
            dz: vec![0.0; nz],
            dz2: vec![0.0; nz],
            dyhat: vec![0.0; nz],
            dth: vec![0.0; l.n_params()],
            alpha: vec![0.0; ne * tp],
            b: vec![0.0; nt * tp],
            beta,
            ga: vec![0.0; ne * tp],
            gb: vec![0.0; nt * tp],
            gc: vec![0.0; nc * tp],
            th: vec![0.0; l.n_params()],
            gt: vec![0.0; l.n_params()],
            vbuf: Vec::new(),
            xbuf: Vec::new(),
            scratch: Scratch::default(),
            tv_state: TvState::default(),
            tv_test: TvState::default(),
        }
    }

    /// F_α and F_β at x; with `grad`, adds λ_α ∇F_α + λ_β ∇F_β (L2; in L1 the variation is in the prox and
    /// `grad` is left as it is).
    pub fn variation(
        &self,
        x: &[f64],
        lam: (f64, f64),
        mut grad: Option<&mut [f64]>,
    ) -> (f64, f64) {
        let t = self.n_times();
        let l1 = self.kind == Variation::L1;
        let rows = |n0: usize, n: usize, lam: f64, grad: &mut Option<&mut [f64]>| {
            let mut f = 0.0;
            for p in n0..n0 + n {
                let r = p * t;
                for m in 0..t - 1 {
                    let v = (x[r + m + 1] - x[r + m]) / self.dtau[m];
                    if l1 {
                        f += v.abs();
                        continue;
                    }
                    f += v * v;
                    if let Some(g) = grad.as_deref_mut() {
                        let d = lam * (2.0 * v / self.dtau[m]);
                        g[r + m + 1] += d;
                        g[r + m] -= d;
                    }
                }
            }
            f
        };
        let fa = rows(0, self.n_alpha, lam.0, &mut grad);
        let fb = match self.vary {
            Vary::AlphaBeta => rows(self.n_alpha, self.n_beta, lam.1, &mut grad),
            Vary::Alpha => 0.0,
        };
        (fa, fb)
    }

    /// Φ_λ at x with its parts; with `grad`, the gradient of the smooth part of Φ (module doc).
    pub fn eval(
        &self,
        x: &[f64],
        lam: (f64, f64),
        mut grad: Option<&mut [f64]>,
        sw: &mut SmoothWorkspace,
    ) -> SmoothValue {
        let l = self.obj.layer();
        let (t, tp) = (l.t, l.tp);
        let k = self.obj.kernel();
        let (ne, nt) = (l.edge_reg.len(), l.n_targets());
        let want_grad = grad.is_some();
        // the weight rows
        for e in 0..ne {
            sw.alpha[e * tp..e * tp + t].copy_from_slice(&x[e * t..(e + 1) * t]);
        }
        if l.baseline_share {
            for i in 0..nt {
                let p = ne + i;
                sw.b[i * tp..i * tp + t].copy_from_slice(&x[p * t..(p + 1) * t]);
            }
        }
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 > 1 {
                for c in c0..c1 {
                    let p = l.beta_ptr[j] + (c - c0);
                    for m in 0..t {
                        sw.beta[c * tp + m] = x[self.at(p, m)];
                    }
                }
            }
        }
        let ws = &mut sw.ws;
        ops::act_t(k, &l.x, &l.comp_ptr, &sw.beta, tp, &mut ws.a);
        ops::pred_t(
            k,
            &ws.a,
            &l.edge_ptr,
            &l.edge_reg,
            &sw.alpha,
            l.baseline_share.then_some(&sw.b[..]),
            tp,
            &mut ws.z,
        );
        ops::transform(
            k,
            &ws.z,
            self.obj.settings().transform,
            &mut ws.yhat,
            want_grad.then_some(&mut ws.gp[..]),
        );
        ws.terms = Terms::default();
        let mut fit = self.obj.fit_on_yhat(ws, want_grad);
        if let Some(g) = grad.as_deref_mut() {
            g.iter_mut().for_each(|v| *v = 0.0);
            ops::back_alpha_t(
                k,
                &ws.r,
                &ws.a,
                &l.edge_ptr,
                &l.edge_reg,
                tp,
                &mut sw.ga,
                l.baseline_share.then_some(&mut sw.gb[..]),
            );
            ops::back_u_t(k, &ws.r, &sw.alpha, &l.edge_ptr, &l.edge_reg, tp, &mut ws.u);
            ops::back_beta_t(k, &ws.u, &l.x, &l.comp_ptr, tp, &mut sw.gc);
            for e in 0..ne {
                g[e * t..(e + 1) * t].copy_from_slice(&sw.ga[e * tp..e * tp + t]);
            }
            if l.baseline_share {
                for i in 0..nt {
                    let p = ne + i;
                    g[p * t..(p + 1) * t].copy_from_slice(&sw.gb[i * tp..i * tp + t]);
                }
            }
            for j in 0..l.regulators.len() {
                let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
                if c1 - c0 > 1 {
                    for c in c0..c1 {
                        let p = l.beta_ptr[j] + (c - c0);
                        let row = &sw.gc[c * tp..(c + 1) * tp];
                        match self.vary {
                            Vary::AlphaBeta => {
                                for m in 0..t {
                                    g[self.index(p, Some(m))] = row[m];
                                }
                            }
                            Vary::Alpha => g[self.index(p, None)] = k.sum4(row),
                        }
                    }
                }
            }
        }
        // the penalties on θ, averaged over t (R30)
        let s = self.obj.settings();
        let any = s.alpha_uniform.is_some()
            || s.beta_uniform.is_some()
            || s.alpha_prior.is_some()
            || self.obj.has_tf_reg();
        if any {
            let inv_t = 1.0 / t as f64;
            let mut first = Terms::default();
            let mut acc = [0.0f64; 4];
            for m in 0..t {
                self.theta_at(x, m, &mut sw.th);
                let gt = grad.is_some().then(|| {
                    sw.gt.iter_mut().for_each(|v| *v = 0.0);
                    &mut sw.gt[..]
                });
                let p = self.obj.penalties(&sw.th, gt, inv_t, true);
                if m == 0 {
                    first = p;
                } else {
                    for (a, (v, v0)) in acc
                        .iter_mut()
                        .zip(term_list(&p).iter().zip(term_list(&first)))
                    {
                        if let (Some(v), Some(v0)) = (v, v0) {
                            *a += v - v0;
                        }
                    }
                }
                if let Some(g) = grad.as_deref_mut() {
                    for (p, &v) in sw.gt.iter().enumerate() {
                        g[self.at(p, m)] += v;
                    }
                }
            }
            for (v0, a) in term_list(&first).into_iter().zip(acc) {
                if let Some(v0) = v0 {
                    fit += v0 + a / t as f64;
                }
            }
        }
        let (f_alpha, f_beta) = self.variation(x, lam, grad);
        SmoothValue {
            phi: fit + lam.0 * f_alpha + lam.1 * f_beta,
            fit,
            f_alpha,
            f_beta,
        }
    }
}

impl SmoothObjective {
    /// The number of α/b parameters (rows 0.. of Θ that F_α covers).
    pub(crate) fn n_alpha_params(&self) -> usize {
        self.n_alpha
    }

    /// The diagonal of the Gauss–Newton matrix of the data term at x (spec §6, the projected Newton preconditioner):
    /// 2·inv_c·Σ wₜ (∂ŷ/∂Θᵢ)², with ∂ŷ/∂Θᵢ through the bilinear z and the transform's derivative; for β the sum over
    /// the regulator's edges (exact when a regulator has one edge per target). The derivative penalty and the
    /// penalties on θ are left out, and every ρ takes the square's weight 2 (ruling R79: a preconditioner only). Uses `eval`'s activities and transform derivative at x.
    pub(crate) fn gn_diag(&self, x: &[f64], out: &mut [f64], sw: &mut SmoothWorkspace) {
        let mut g = vec![0.0; x.len()];
        self.eval(x, (0.0, 0.0), Some(&mut g), sw);
        let l = self.obj.layer();
        let (t, tp) = (l.t, l.tp);
        let (w, inv_c) = self.obj.data_weights();
        let (ne, nt) = (l.edge_reg.len(), l.n_targets());
        let (a, gp) = (&sw.ws.a, &sw.ws.gp);
        out.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..nt {
            for e in l.edge_ptr[i]..l.edge_ptr[i + 1] {
                let j = l.edge_reg[e];
                for m in 0..t {
                    let d = gp[i * tp + m] * a[j * tp + m];
                    out[e * t + m] = 2.0 * inv_c * w[m] * (d * d);
                }
            }
            if l.baseline_share {
                let p = ne + i;
                for m in 0..t {
                    let d = gp[i * tp + m];
                    out[p * t + m] = 2.0 * inv_c * w[m] * (d * d);
                }
            }
        }
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 < 2 {
                continue;
            }
            for i in 0..nt {
                for e in l.edge_ptr[i]..l.edge_ptr[i + 1] {
                    if l.edge_reg[e] != j {
                        continue;
                    }
                    for c in c0..c1 {
                        let p = l.beta_ptr[j] + (c - c0);
                        for m in 0..t {
                            let d = gp[i * tp + m] * sw.alpha[e * tp + m] * l.x[c * tp + m];
                            out[self.at(p, m)] += 2.0 * inv_c * w[m] * (d * d);
                        }
                    }
                }
            }
        }
    }
}

impl SmoothObjective {
    /// Spec §6 S3: ΔΦ_λ = Φ_λ(x + d) − Φ_λ(x) as a sum of per-term differences, without forming Φ: Δz = Δb +
    /// Σ (Δα ⊙ A + (α + Δα) ⊙ ΔA), ΔA = Σ Δβ ⊙ x (exact algebra of the bilinear z, `ops` kernels); Δŷ by
    /// `ops::transform_delta`; the data term and derivative penalty by `Objective::fit_delta`; the penalties per t by
    /// `Objective::penalties_delta`, averaged over t; F_α and F_β by Δv(2v + Δv) (L1: |v + Δv| − |v|). Returns the differences of Φ,
    /// out = ∇²F_fit·v, exact (R116), forward over reverse: the tangents of the layer along v (ΔA = act(Δβ), Δz =
    /// pred(A, Δα, Δb) + pred(ΔA, α), Δŷ = g′Δz), Δr = Δq·g′ + q·g″·Δz with Δq from `fit_hess_on_yhat`, then the
    /// gradient's rows differentiated (∂α: Δr·A + r·ΔA; u: α·Δr + Δα·r; ∂β: Δu·X); the penalties' gradient is
    /// affine in θ (TFOpt's |β| is the prox's), so their part is G(v) − G(0), per t.
    pub fn hess_fit_vec(&self, x: &[f64], v: &[f64], out: &mut [f64], sw: &mut SmoothWorkspace) {
        let l = self.obj.layer();
        let (t, tp) = (l.t, l.tp);
        let k = self.obj.kernel();
        let (ne, nt) = (l.edge_reg.len(), l.n_targets());
        let tr = self.obj.settings().transform;
        // the point: A, z, ŷ, g′, q, r in `sw.ws`, α, b, β in `sw`
        let mut g = vec![0.0; x.len()];
        self.eval(x, (0.0, 0.0), Some(&mut g), sw);
        for e in 0..ne {
            sw.dalpha[e * tp..e * tp + t].copy_from_slice(&v[e * t..(e + 1) * t]);
        }
        if l.baseline_share {
            for i in 0..nt {
                let p = ne + i;
                sw.db[i * tp..i * tp + t].copy_from_slice(&v[p * t..(p + 1) * t]);
            }
        }
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 > 1 {
                for c in c0..c1 {
                    let p = l.beta_ptr[j] + (c - c0);
                    for m in 0..t {
                        sw.dbeta[c * tp + m] = v[self.at(p, m)];
                    }
                }
            }
        }
        let ws = &sw.ws;
        ops::act_t(k, &l.x, &l.comp_ptr, &sw.dbeta, tp, &mut sw.da);
        ops::pred_t(
            k,
            &ws.a,
            &l.edge_ptr,
            &l.edge_reg,
            &sw.dalpha,
            l.baseline_share.then_some(&sw.db[..]),
            tp,
            &mut sw.dz,
        );
        ops::pred_t(
            k,
            &sw.da,
            &l.edge_ptr,
            &l.edge_reg,
            &sw.alpha,
            None,
            tp,
            &mut sw.dz2,
        );
        k.axpy(&mut sw.dz, 1.0, &sw.dz2);
        let nz = ws.z.len();
        let mut gpp = vec![0.0; nz];
        ops::transform_second(&ws.z, tr, &mut gpp);
        for i in 0..nz {
            sw.dyhat[i] = ws.gp[i] * sw.dz[i];
        }
        let mut dr = vec![0.0; nz];
        self.obj.fit_hess_on_yhat(&ws.yhat, &sw.dyhat, &mut dr);
        for i in 0..nz {
            dr[i] = dr[i] * ws.gp[i] + ws.q[i] * gpp[i] * sw.dz[i];
        }
        // ∂α and ∂b
        let (mut ga, mut ga2) = (vec![0.0; sw.ga.len()], vec![0.0; sw.ga.len()]);
        let mut gb = vec![0.0; sw.gb.len()];
        ops::back_alpha_t(
            k,
            &dr,
            &ws.a,
            &l.edge_ptr,
            &l.edge_reg,
            tp,
            &mut ga,
            l.baseline_share.then_some(&mut gb[..]),
        );
        ops::back_alpha_t(
            k,
            &ws.r,
            &sw.da,
            &l.edge_ptr,
            &l.edge_reg,
            tp,
            &mut ga2,
            None,
        );
        k.axpy(&mut ga, 1.0, &ga2);
        // ∂β: u = Σ α r, Δu = Σ α Δr + Δα r
        let (mut du, mut du2) = (vec![0.0; ws.u.len()], vec![0.0; ws.u.len()]);
        ops::back_u_t(k, &dr, &sw.alpha, &l.edge_ptr, &l.edge_reg, tp, &mut du);
        ops::back_u_t(k, &ws.r, &sw.dalpha, &l.edge_ptr, &l.edge_reg, tp, &mut du2);
        k.axpy(&mut du, 1.0, &du2);
        let mut gc = vec![0.0; sw.gc.len()];
        ops::back_beta_t(k, &du, &l.x, &l.comp_ptr, tp, &mut gc);
        out.iter_mut().for_each(|o| *o = 0.0);
        for e in 0..ne {
            out[e * t..(e + 1) * t].copy_from_slice(&ga[e * tp..e * tp + t]);
        }
        if l.baseline_share {
            for i in 0..nt {
                let p = ne + i;
                out[p * t..(p + 1) * t].copy_from_slice(&gb[i * tp..i * tp + t]);
            }
        }
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 > 1 {
                for c in c0..c1 {
                    let p = l.beta_ptr[j] + (c - c0);
                    let row = &gc[c * tp..(c + 1) * tp];
                    match self.vary {
                        Vary::AlphaBeta => {
                            for m in 0..t {
                                out[self.index(p, Some(m))] = row[m];
                            }
                        }
                        Vary::Alpha => out[self.index(p, None)] = k.sum4(row),
                    }
                }
            }
        }
        // the penalties, averaged over t as in `eval`: G(v_m) − G(0)
        let s = self.obj.settings();
        if s.alpha_uniform.is_some()
            || s.beta_uniform.is_some()
            || s.alpha_prior.is_some()
            || self.obj.has_tf_reg()
        {
            let inv_t = 1.0 / t as f64;
            let np = sw.th.len();
            let (mut g1, mut g0) = (vec![0.0; np], vec![0.0; np]);
            let zero = vec![0.0; np];
            self.obj.penalties(&zero, Some(&mut g0), inv_t, true);
            for m in 0..t {
                self.theta_at(v, m, &mut sw.th);
                g1.iter_mut().for_each(|o| *o = 0.0);
                self.obj.penalties(&sw.th, Some(&mut g1), inv_t, true);
                for p in 0..np {
                    out[self.at(p, m)] += g1[p] - g0[p];
                }
            }
        }
    }

    /// F_fit, F_α and F_β. Its precision follows the size of the change, not of Φ.
    pub fn delta(
        &self,
        x: &[f64],
        d: &[f64],
        lam: (f64, f64),
        sw: &mut SmoothWorkspace,
    ) -> SmoothValue {
        let l = self.obj.layer();
        let (t, tp) = (l.t, l.tp);
        let k = self.obj.kernel();
        let (ne, nt) = (l.edge_reg.len(), l.n_targets());
        for e in 0..ne {
            sw.alpha[e * tp..e * tp + t].copy_from_slice(&x[e * t..(e + 1) * t]);
            sw.dalpha[e * tp..e * tp + t].copy_from_slice(&d[e * t..(e + 1) * t]);
        }
        if l.baseline_share {
            for i in 0..nt {
                let p = ne + i;
                sw.b[i * tp..i * tp + t].copy_from_slice(&x[p * t..(p + 1) * t]);
                sw.db[i * tp..i * tp + t].copy_from_slice(&d[p * t..(p + 1) * t]);
            }
        }
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 > 1 {
                for c in c0..c1 {
                    let p = l.beta_ptr[j] + (c - c0);
                    for m in 0..t {
                        sw.beta[c * tp + m] = x[self.at(p, m)];
                        sw.dbeta[c * tp + m] = d[self.at(p, m)];
                    }
                }
            }
        }
        sw.alpha1.copy_from_slice(&sw.alpha);
        k.axpy(&mut sw.alpha1, 1.0, &sw.dalpha);
        let ws = &mut sw.ws;
        ops::act_t(k, &l.x, &l.comp_ptr, &sw.beta, tp, &mut ws.a);
        ops::pred_t(
            k,
            &ws.a,
            &l.edge_ptr,
            &l.edge_reg,
            &sw.alpha,
            l.baseline_share.then_some(&sw.b[..]),
            tp,
            &mut ws.z,
        );
        ops::transform(k, &ws.z, self.obj.settings().transform, &mut ws.yhat, None);
        ops::act_t(k, &l.x, &l.comp_ptr, &sw.dbeta, tp, &mut sw.da);
        ops::pred_t(
            k,
            &ws.a,
            &l.edge_ptr,
            &l.edge_reg,
            &sw.dalpha,
            l.baseline_share.then_some(&sw.db[..]),
            tp,
            &mut sw.dz,
        );
        ops::pred_t(
            k,
            &sw.da,
            &l.edge_ptr,
            &l.edge_reg,
            &sw.alpha1,
            None,
            tp,
            &mut sw.dz2,
        );
        k.axpy(&mut sw.dz, 1.0, &sw.dz2);
        ops::transform_delta(&ws.z, &sw.dz, self.obj.settings().transform, &mut sw.dyhat);
        let mut fit = self.obj.fit_delta(&ws.yhat, &sw.dyhat, &mut ws.rows);
        let s = self.obj.settings();
        if s.alpha_uniform.is_some()
            || s.beta_uniform.is_some()
            || s.alpha_prior.is_some()
            || self.obj.has_tf_reg()
        {
            let mut acc = 0.0;
            for m in 0..t {
                self.theta_at(x, m, &mut sw.th);
                self.theta_at(d, m, &mut sw.dth);
                acc += self.obj.penalties_delta(&sw.th, &sw.dth);
            }
            fit += acc / t as f64;
        }
        let (f_alpha, f_beta) = self.variation_delta(x, d);
        SmoothValue {
            phi: fit + lam.0 * f_alpha + lam.1 * f_beta,
            fit,
            f_alpha,
            f_beta,
        }
    }

    /// ΔF_α and ΔF_β for x → x + d: Σ Δv(2v + Δv), v = (x_{m+1} − x_m)/Δτ_m, Δv likewise from d.
    pub fn variation_delta(&self, x: &[f64], d: &[f64]) -> (f64, f64) {
        let t = self.n_times();
        let l1 = self.kind == Variation::L1;
        let rows = |n0: usize, n: usize| {
            let mut f = 0.0;
            for p in n0..n0 + n {
                let r = p * t;
                for m in 0..t - 1 {
                    let v = (x[r + m + 1] - x[r + m]) / self.dtau[m];
                    let dv = (d[r + m + 1] - d[r + m]) / self.dtau[m];
                    f += if l1 {
                        (v + dv).abs() - v.abs()
                    } else {
                        dv * (2.0 * v + dv)
                    };
                }
            }
            f
        };
        let fa = rows(0, self.n_alpha);
        let fb = match self.vary {
            Vary::AlphaBeta => rows(self.n_alpha, self.n_beta),
            Vary::Alpha => 0.0,
        };
        (fa, fb)
    }
}

/// The penalty terms in the order the static objective adds them.
fn term_list(p: &Terms) -> [Option<f64>; 4] {
    [p.tf_reg, p.alpha_prior, p.alpha_uniform, p.beta_uniform]
}

impl Domain {
    /// A domain of `n` entries from its blocks (lower, upper and the L1 weight of each entry taken from them).
    pub fn from_blocks(n: usize, blocks: Vec<Block>) -> Domain {
        let (mut lower, mut upper, mut l1) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for b in &blocks {
            for (k, &i) in b.idx.iter().enumerate() {
                (lower[i], upper[i], l1[i]) = match &b.coord {
                    Some(cd) => (cd.lo[k], cd.hi[k], 0.0),
                    None => (b.lo, b.hi, b.c),
                };
            }
        }
        Domain {
            scale: 1.0,
            blocks,
            lower,
            upper,
            l1,
            tv: None,
            split: None,
        }
    }

    /// S of SPG_PG_TOL (S4).
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The projection blocks.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// The lower bound of each entry.
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// The upper bound of each entry.
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// The L1 weight of each entry.
    pub fn l1_weights(&self) -> &[f64] {
        &self.l1
    }

    /// The L1 variation rows, if this domain has any.
    pub fn tv(&self) -> Option<&TvRows> {
        self.tv.as_ref()
    }

    /// h(x): the part of F_fit the proximal step takes (Σ cᵢ |xᵢ|), plus λF of the L1 variation.
    pub fn h(&self, x: &[f64]) -> f64 {
        match &self.tv {
            None => self.h_l1(x),
            Some(tv) => self.h_l1(x) + tv_value(x, tv),
        }
    }

    /// Σ cᵢ |xᵢ|.
    fn h_l1(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for b in &self.blocks {
            if b.c > 0.0 {
                match &b.coord {
                    None => {
                        for &i in &b.idx {
                            s += b.c * x[i].abs();
                        }
                    }
                    Some(cd) => {
                        let t = cd.kinks.len() / b.idx.len();
                        for (k, &i) in b.idx.iter().enumerate() {
                            for &kt in &cd.kinks[k * t..(k + 1) * t] {
                                s += b.c * (x[i] - kt).abs();
                            }
                        }
                    }
                }
            }
        }
        s
    }

    /// out = g minus its mean over each block (every entry of Θ is in one block).
    pub fn center(&self, g: &[f64], out: &mut [f64]) {
        for b in &self.blocks {
            let mut m = 0.0;
            for &i in &b.idx {
                m += g[i];
            }
            m /= b.idx.len() as f64;
            for &i in &b.idx {
                out[i] = g[i] - m;
            }
        }
    }

    /// out = argmin ½‖y − v‖² + step·h(y) over the blocks (the projection when h = 0). With the L1 variation and
    /// step > 0, by groups (`TvSplit`, R113): the free blocks projected, the pairs by `tv1d`, the rest by
    /// `tv::prox_tv` around their blocks' prox, warm-started from `ws.tv_state`.
    pub fn prox(&self, v: &[f64], step: f64, out: &mut [f64], ws: &mut SmoothWorkspace) {
        let (Some(tv), Some(split)) =
            (self.tv.as_ref().filter(|_| step > 0.0), self.split.as_ref())
        else {
            return self.prox_blocks(v, step, out, ws);
        };
        for &k in &split.free {
            self.prox_block(&self.blocks[k], v, step, out, ws);
        }
        let t = tv.t;
        let (mut u, mut w, mut y) = (vec![0.0; t], vec![0.0; t - 1], vec![0.0; t]);
        for pr in &split.pairs {
            let (p, q) = (pr.p.0, pr.q.0);
            for m in 0..t {
                u[m] = 0.5 * (v[p + m] - v[q + m] + 1.0);
            }
            for m in 0..t - 1 {
                w[m] = 0.5 * step * (pr.p.1 + pr.q.1) * tv.inv_dtau[m];
            }
            tv1d(&u, &w, &mut y);
            for m in 0..t {
                // (y_p, 1 − y_p) through the block's projection: its sum to the ulp, as at every block
                let b = &self.blocks[pr.blocks[m]];
                let yp = y[m].clamp(pr.lo, pr.hi);
                ws.vbuf.clear();
                ws.vbuf.extend(
                    b.idx
                        .iter()
                        .map(|&i| if i == p + m { yp } else { 1.0 - yp }),
                );
                ws.xbuf.clear();
                ws.xbuf.resize(2, 0.0);
                prox_project_with(&ws.vbuf, b.lo, b.hi, 0.0, &mut ws.xbuf, &mut ws.scratch);
                for (&i, &x) in b.idx.iter().zip(&ws.xbuf) {
                    out[i] = x;
                }
            }
        }
        let Some((rows, hard)) = &split.hard else {
            return;
        };
        let mut state = std::mem::take(&mut ws.tv_state);
        if state.u.len() != rows.rows.len() * (t - 1) {
            state.u.clear();
        }
        let mut xu = out.to_vec();
        let cell = RefCell::new(&mut *ws);
        prox_tv(
            v,
            step,
            rows,
            step,
            &|z, s, y| {
                for &k in hard {
                    self.prox_block(&self.blocks[k], z, s, y, &mut cell.borrow_mut());
                }
            },
            &|x| self.h_l1(x),
            TV_TOL_REL * SPG_PG_TOL * self.scale.max(1.0),
            TV_MAXITER,
            &mut state,
            &mut xu,
        );
        ws.tv_state = state;
        for &k in hard {
            for &i in &self.blocks[k].idx {
                out[i] = xu[i];
            }
        }
    }

    /// The prox of the blocks alone: argmin ½‖y − v‖² + step·Σ cᵢ |yᵢ| over the blocks.
    fn prox_blocks(&self, v: &[f64], step: f64, out: &mut [f64], ws: &mut SmoothWorkspace) {
        for b in &self.blocks {
            self.prox_block(b, v, step, out, ws);
        }
    }

    /// `prox_blocks` for one block: its entries of `out` from those of `v`.
    fn prox_block(
        &self,
        b: &Block,
        v: &[f64],
        step: f64,
        out: &mut [f64],
        ws: &mut SmoothWorkspace,
    ) {
        ws.vbuf.clear();
        ws.vbuf.extend(b.idx.iter().map(|&i| v[i]));
        ws.xbuf.clear();
        ws.xbuf.resize(b.idx.len(), 0.0);
        if let Some(cd) = &b.coord {
            prox_shift(
                &ws.vbuf,
                &cd.lo,
                &cd.hi,
                cd.sum,
                &cd.kinks,
                step * b.c,
                &mut ws.xbuf,
            );
        } else {
            prox_project_with(
                &ws.vbuf,
                b.lo,
                b.hi,
                step * b.c,
                &mut ws.xbuf,
                &mut ws.scratch,
            );
        }
        for (&i, &y) in b.idx.iter().zip(&ws.xbuf) {
            out[i] = y;
        }
    }
}
