//! The chosen point of the front, its band and the variation of the edges (spec §6 Selection, Uncertainty; task 9d).
//!
//! **Cross-validation (`cv`).** For each interior time index m (1 ≤ m ≤ T − 2) the fold is the smooth problem on the
//! layer without that time (`SmoothObjective::fold`: the static objective rebuilt on the kept data, τ the full
//! design's without τₘ), with its own scales (S1, from the full static solution; ruling R93). Every front point is
//! refitted on every fold at its own λ̂ (λ = λ̂·C_fit/C of the fold, so that the fold keeps the point's balance of fit
//! and variation), warm-started from the point's Θ without time m, by one Φ solve (`solve_phi`); the λ = ∞ point is
//! refitted by one static SLSQP start from the static solution. The left-out values are predicted with the weights
//! interpolated linearly in τ between the fold's neighbours of tₘ (a convex combination, so every block stays on its
//! simplex; shared β as they are), and scored with the preset's data term at tₘ: inv_c·wₘ·Σ_targets ρ(y − ŷ) of the
//! full problem (ruling R94). The point's score is the mean over the folds. The chosen point has the lowest score
//! among the points that pass A9's KKT test (all points if none does); ties go to the first in front order (λ = ∞
//! first, so the smoother point).
//!
//! **Knee (`knee`).** Kneedle (Satopää et al. 2011) on the normalised curve x = F_var/F_var,free, y = u (S2's
//! coordinates, F_var = F_α + F_β): for a decreasing convex curve the knee is the point farthest below the chord from
//! (0, 1) to (1, 0), argmax (1 − x − y), over the same candidates and with the same ties (ruling R95). The argmax is
//! never a dominated point, so the 2-D front needs no separate rule.
//!
//! **Band.** At the chosen point, the elementwise min and max of Θ over its accepted starts: KKT passed and
//! |Φ_λ − Φ_best| ≤ BAND_REL·|Φ_best|, Φ_λ at the point's λ, Φ_best the lowest over the KKT-passed starts; the
//! selected start always counts. At λ = ∞ the starts are the static solve's accepted starts, by their objective
//! (ruling R96).
use crate::smooth::front::{par_map, Front, FrontPoint};
use crate::smooth::objective::{SmoothObjective, Variation};
use crate::smooth::scale::scales;
use crate::smooth::shift::refine_static;
use crate::smooth::spg::SpgStatus;
use crate::solve::{solve_start, Geometry, Rule, Solution};
use crate::warning::Warning;

/// ACCEPTANCE: Φ within this (relative) of the best start is in the band.
pub const BAND_REL: f64 = 1e-6;

/// `weight_time_select`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectRule {
    /// Leave-one-time-out cross-validation over the interior times.
    Cv,
    /// The knee of the front.
    Knee,
}

impl SelectRule {
    /// The rule from its config name: `knee`, else `cv`.
    pub fn parse(s: &str) -> SelectRule {
        if s == "knee" {
            SelectRule::Knee
        } else {
            SelectRule::Cv
        }
    }

    /// The rule's config name.
    pub fn as_str(self) -> &'static str {
        match self {
            SelectRule::Cv => "cv",
            SelectRule::Knee => "knee",
        }
    }
}

/// The refits of one front point.
#[derive(Debug, Clone, PartialEq)]
pub struct CvScore {
    /// Mean over the folds of the score at the left-out time.
    pub score: f64,
    /// Score per fold, in fold order (interior times 1..T−2).
    pub folds: Vec<f64>,
    /// Folds whose refit did not pass its KKT test (scored all the same).
    pub refits_not_kkt: usize,
}

/// The chosen point and its band.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// The rule used.
    pub rule: SelectRule,
    /// Index into `Front::points`.
    pub index: usize,
    /// Per front point (cv; empty for knee).
    pub cv: Vec<CvScore>,
    /// Θ of the accepted starts of the chosen point (the band), the point's own Θ last.
    pub band: Vec<Vec<f64>>,
    /// What the selection reported.
    pub warnings: Vec<Warning>,
}

/// Interior time indices left out by the folds.
pub fn folds(t: usize) -> Vec<usize> {
    (1..t.saturating_sub(1)).collect()
}

/// Θ without time index m, in the fold's layout.
pub fn drop_time(so: &SmoothObjective, fold: &SmoothObjective, x: &[f64], m: usize) -> Vec<f64> {
    let n_params = so.objective().layer().n_params();
    let mut out = vec![0.0; fold.n_vars()];
    let mut th = vec![0.0; n_params];
    for (mf, mm) in (0..so.n_times()).filter(|&i| i != m).enumerate() {
        so.theta_at(x, mm, &mut th);
        for (p, &v) in th.iter().enumerate() {
            out[fold.index_at(p, mf)] = v;
        }
    }
    out
}

/// θ(tₘ) (static layout) interpolated linearly in τ between the fold's neighbours of the left-out time m.
pub fn interpolate(fold: &SmoothObjective, x: &[f64], m: usize, tau: &[f64]) -> Vec<f64> {
    let n = fold.objective().layer().n_params();
    let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
    fold.theta_at(x, m - 1, &mut a);
    fold.theta_at(x, m, &mut b);
    let w = (tau[m] - tau[m - 1]) / (tau[m + 1] - tau[m - 1]);
    a.iter()
        .zip(&b)
        .map(|(p, q)| (1.0 - w) * p + w * q)
        .collect()
}

/// The data term of the full problem at time index m for the static θ: inv_c·wₘ·Σ_targets ρ(y − ŷ).
fn score_at(so: &SmoothObjective, theta: &[f64], m: usize) -> f64 {
    let obj = so.objective();
    let l = obj.layer();
    let mut ws = obj.workspace();
    let yhat = obj.prediction(theta, &mut ws);
    let (w, inv_c) = obj.data_weights();
    let rho = obj.rho();
    let s: f64 = (0..l.n_targets())
        .map(|k| rho.eval(l.y[k * l.tp + m] - yhat[k * l.tp + m]).0)
        .sum();
    inv_c * w[m] * s
}

/// The candidates of the choice: the points passing A9's KKT test, else every point.
fn candidates(f: &Front) -> Vec<usize> {
    let c: Vec<usize> = (0..f.points.len())
        .filter(|&i| f.points[i].kkt_passed)
        .collect();
    if c.is_empty() {
        (0..f.points.len()).collect()
    } else {
        c
    }
}

/// argmin of `key` over the candidates, ties to the first.
fn argbest(c: &[usize], key: impl Fn(usize) -> f64) -> usize {
    let mut best = c[0];
    for &i in &c[1..] {
        if key(i) < key(best) {
            best = i;
        }
    }
    best
}

/// Kneedle's knee: argmax (1 − x − y) with x = F_var/F_var,free, y = u.
pub fn knee(f: &Front) -> usize {
    let free = f.free.1 + f.free.2;
    let x = |p: &FrontPoint| {
        if free > 0.0 {
            (p.f_alpha + p.f_beta) / free
        } else {
            0.0
        }
    };
    argbest(&candidates(f), |i| {
        let p = &f.points[i];
        x(p) + p.u - 1.0
    })
}

/// The cross-validation scores of every front point.
pub fn cv_scores(
    so: &SmoothObjective,
    f: &Front,
    geometry: &Geometry,
    rule: &Rule,
    theta_static: &[f64],
) -> Result<Vec<CvScore>, String> {
    let ms = folds(so.n_times());
    let l1 = so.variation_kind() == Variation::L1;
    let mut fold_so = Vec::with_capacity(ms.len());
    for &m in &ms {
        let mut fo = so.fold(m, geometry)?;
        // in L1 the scales (λ_max) are those of the fold's own static point, set below
        if !l1 {
            let sc = scales(&fo, theta_static);
            fo.set_scales(sc);
        }
        fold_so.push(fo);
    }
    // each fold's static solution (one SLSQP start from the full static solution, on the fold's data): the λ = ∞
    // refit, and the warm start of every finite point's refit, so that no refit starts from Θ fitted to the
    // left-out time (ruling R93)
    let fold_static: Vec<(Vec<f64>, bool)> = par_map(&fold_so, |fo| {
        let o = solve_start(fo.objective(), geometry, 0, theta_static, rule);
        let ok = o.kkt.passed;
        if fo.variation_kind() == Variation::L1 {
            let (xt, _) = refine_static(fo, &fo.tile(&o.x), &mut fo.workspace());
            ((0..o.x.len()).map(|p| xt[fo.index_at(p, 0)]).collect(), ok)
        } else {
            (o.x, ok)
        }
    });
    if l1 {
        for (fo, st) in fold_so.iter_mut().zip(&fold_static) {
            let sc = scales(fo, &st.0);
            fo.set_scales(sc);
        }
    }
    let jobs: Vec<(usize, usize)> = (0..f.points.len())
        .flat_map(|i| (0..ms.len()).map(move |j| (i, j)))
        .collect();
    let runs: Vec<(f64, bool)> = par_map(&jobs, |&(i, j)| {
        let (m, fo, p) = (ms[j], &fold_so[j], &f.points[i]);
        let (theta, kkt) = if p.lambda_alpha.is_infinite() {
            fold_static[j].clone()
        } else {
            let sc = fo.scales().expect("fold scales");
            let lam = if l1 {
                sc.lambda((p.lambda_hat_alpha, p.lambda_hat_beta))
            } else {
                let lam = |lh: f64, c: f64| if c > 0.0 { lh * sc.c_fit / c } else { 0.0 };
                (
                    lam(p.lambda_hat_alpha, sc.c_alpha),
                    lam(p.lambda_hat_beta, sc.c_beta),
                )
            };
            let mut sw = fo.workspace();
            let x0 = fo.tile(&fold_static[j].0);
            let r = fo.solve(&x0, lam, &mut sw);
            let ok = r.status == SpgStatus::Converged || r.pg <= r.tol.max(fo.pg_floor(&r.x, lam));
            (interpolate(fo, &r.x, m, so.tau()), ok)
        };
        (score_at(so, &theta, m), kkt)
    });
    Ok(runs
        .chunks(ms.len())
        .map(|c| {
            let folds: Vec<f64> = c.iter().map(|r| r.0).collect();
            CvScore {
                score: folds.iter().sum::<f64>() / folds.len() as f64,
                refits_not_kkt: c.iter().filter(|r| !r.1).count(),
                folds,
            }
        })
        .collect())
}

/// Θ of the accepted starts of point `i` (the static solve's at λ = ∞, tiled), the point's own Θ last.
pub fn band_thetas(so: &SmoothObjective, f: &Front, i: usize, sol: &Solution) -> Vec<Vec<f64>> {
    let p = &f.points[i];
    if p.starts.is_empty() {
        let best = sol.selected().fun;
        let mut v: Vec<Vec<f64>> = sol
            .outcomes
            .iter()
            .filter(|o| o.accepted && (o.fun - best).abs() <= BAND_REL * best.abs())
            .map(|o| so.tile(&o.x))
            .collect();
        v.push(p.theta.clone());
        v
    } else {
        let lam = (p.lambda_alpha, p.lambda_beta);
        let mut sw = so.workspace();
        let phi: Vec<f64> = p
            .starts
            .iter()
            .map(|s| so.eval(&s.theta, lam, None, &mut sw).phi)
            .collect();
        let best = p
            .starts
            .iter()
            .zip(&phi)
            .filter(|(s, _)| s.kkt_passed)
            .map(|(_, v)| *v)
            .fold(f64::INFINITY, f64::min);
        let mut v: Vec<Vec<f64>> = p
            .starts
            .iter()
            .zip(&phi)
            .filter(|(s, v)| s.kkt_passed && (*v - best).abs() <= BAND_REL * best.abs())
            .map(|(s, _)| s.theta.clone())
            .collect();
        v.push(p.theta.clone());
        v
    }
}

/// Elementwise min/max of Θ over the accepted starts of point `i`, and their number (the point itself not counted).
pub fn band(
    so: &SmoothObjective,
    f: &Front,
    i: usize,
    sol: &Solution,
) -> (Vec<f64>, Vec<f64>, usize) {
    let p = &f.points[i];
    let thetas = band_thetas(so, f, i, sol);
    let n = p.theta.len();
    let (mut lo, mut hi) = (p.theta.clone(), p.theta.clone());
    for t in &thetas {
        for k in 0..n {
            lo[k] = lo[k].min(t[k]);
            hi[k] = hi[k].max(t[k]);
        }
    }
    (lo, hi, thetas.len() - 1)
}

/// Total variation Σₘ |θ(tₘ₊₁) − θ(tₘ)| and max |Δθ| of every static parameter at Θ (0 for a shared β).
pub fn variation(so: &SmoothObjective, x: &[f64]) -> Vec<(f64, f64)> {
    let n = so.objective().layer().n_params();
    let t = so.n_times();
    let mut rows = vec![vec![0.0; n]; t];
    for (m, r) in rows.iter_mut().enumerate() {
        so.theta_at(x, m, r);
    }
    (0..n)
        .map(|p| {
            let d: Vec<f64> = (1..t)
                .map(|m| (rows[m][p] - rows[m - 1][p]).abs())
                .collect();
            (d.iter().sum(), d.iter().fold(0.0f64, |a, &b| a.max(b)))
        })
        .collect()
}

/// The chosen point (`weight_time_select`) and its band. A cross-validation that cannot be built (a fold's static
/// objective refused) falls back to the knee, with a Warning.
pub fn select(
    so: &SmoothObjective,
    f: &Front,
    select_rule: SelectRule,
    geometry: &Geometry,
    rule: &Rule,
    sol: &Solution,
) -> Selection {
    let theta_static = &sol.selected().x;
    let mut warnings = Vec::new();
    let (select_rule, index, cv) = match select_rule {
        SelectRule::Knee => (SelectRule::Knee, knee(f), Vec::new()),
        SelectRule::Cv if folds(so.n_times()).is_empty() || f.points.len() == 1 => {
            (SelectRule::Cv, 0, Vec::new())
        }
        SelectRule::Cv => match cv_scores(so, f, geometry, rule, theta_static) {
            Ok(cv) => {
                let i = argbest(&candidates(f), |i| cv[i].score);
                (SelectRule::Cv, i, cv)
            }
            Err(e) => {
                warnings.push(Warning::new(
                    "smooth_cv_refused",
                    format!("weight_time_select = 'cv' could not run ({e}); the knee was used"),
                ));
                (SelectRule::Knee, knee(f), Vec::new())
            }
        },
    };
    Selection {
        rule: select_rule,
        index,
        cv,
        band: band_thetas(so, f, index, sol),
        warnings,
    }
}
