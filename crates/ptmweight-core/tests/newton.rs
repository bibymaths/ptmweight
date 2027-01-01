//! Spec §6 projected Newton refinement (R65): on an invented ill-conditioned quadratic with bounds and sum
//! constraints, the refinement reaches the A9 stop where SPG stops at its iteration limit, and its point is the
//! solution of the dense KKT system of the quadratic programme.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use common::layer;
use ptmweight_core::config::{FitMode, KinoptLoss, Transform, WeightTimeConfig};
use ptmweight_core::objective::{LossKind, Objective, ObjectiveSettings};
use ptmweight_core::problem::Layer;
use ptmweight_core::smooth::newton::refine;
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::smooth::scale::hess_inf;
use ptmweight_core::smooth::shift::smooth_solve;
use ptmweight_core::smooth::spg::{SpgStatus, SPG_MAXITER};
use ptmweight_core::solve::Geometry;

/// A smooth objective whose F_fit is a quadratic in Θ: square loss, no transform, every regulator with one
/// component (β fixed at 1), KinOpt's bounds [0, 1] and Σ = 1 per target and t.
fn quadratic(seed: u64) -> SmoothObjective {
    let obj = Objective::new(
        Layer::new(layer_spec(seed)).unwrap(),
        ObjectiveSettings {
            loss: LossKind::Kinopt(KinoptLoss::Base),
            transform: Transform::None,
            alpha_uniform: None,
            beta_uniform: None,
            derivative: None,
            alpha_prior: None,
        },
    )
    .unwrap();
    let g = Geometry::new(obj.layer(), -4.0, 4.0);
    let wt = WeightTimeConfig {
        mode: FitMode::Smooth,
        ..WeightTimeConfig::default()
    };
    SmoothObjective::new(obj, &g, &wt).unwrap()
}

/// The dense Hessian of Φ_λ (exact: Φ is quadratic, so gradient differences of unit steps are its columns).
fn dense_hessian(so: &SmoothObjective, lam: (f64, f64)) -> (Vec<f64>, Vec<f64>) {
    let n = so.n_vars();
    let mut sw = so.workspace();
    let x0 = vec![0.0; n];
    let mut g0 = vec![0.0; n];
    so.eval(&x0, lam, Some(&mut g0), &mut sw);
    let mut h = vec![0.0; n * n];
    let mut g1 = vec![0.0; n];
    for j in 0..n {
        let mut x = x0.clone();
        x[j] = 1.0;
        so.eval(&x, lam, Some(&mut g1), &mut sw);
        for i in 0..n {
            h[i * n + j] = g1[i] - g0[i];
        }
    }
    // symmetrise the rounding away
    for i in 0..n {
        for j in 0..i {
            let m = 0.5 * (h[i * n + j] + h[j * n + i]);
            h[i * n + j] = m;
            h[j * n + i] = m;
        }
    }
    (h, g0)
}

/// Gaussian elimination with partial pivoting.
fn solve_dense(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap();
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            b.swap(k, p);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            for j in k..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in k + 1..n {
            s -= a[k * n + j] * b[j];
        }
        b[k] = s / a[k * n + k];
    }
    b
}

/// The QP's solution on the active set `at_bound` (entries held at their bound) by the dense KKT system
/// [H_FF Aᵀ; A 0], and the KKT check of the result: feasible, and every held entry's multiplier of the right sign.
fn dense_kkt(
    so: &SmoothObjective,
    lam: (f64, f64),
    x: &[f64],
    at_bound: &[bool],
) -> (Vec<f64>, bool) {
    let n = so.n_vars();
    let (h, g0) = dense_hessian(so, lam);
    let free: Vec<usize> = (0..n).filter(|&i| !at_bound[i]).collect();
    // the blocks with a free entry (a block held entirely is already feasible)
    let blocks: Vec<Vec<usize>> = so
        .blocks()
        .iter()
        .map(|b| b.idx.clone())
        .filter(|idx| idx.iter().any(|&i| !at_bound[i]))
        .collect();
    let nf = free.len();
    let nb = blocks.len();
    let m = nf + nb;
    let mut a = vec![0.0; m * m];
    let mut rhs = vec![0.0; m];
    let pos = |i: usize| free.iter().position(|&f| f == i);
    for (r, &i) in free.iter().enumerate() {
        for (c, &j) in free.iter().enumerate() {
            a[r * m + c] = h[i * n + j];
        }
        // ∇Φ(x) = g0 + H x; the held entries enter the right-hand side
        rhs[r] = -g0[i]
            - (0..n)
                .filter(|&j| at_bound[j])
                .map(|j| h[i * n + j] * x[j])
                .sum::<f64>();
    }
    for (b, idx) in blocks.iter().enumerate() {
        let held: f64 = idx.iter().filter(|&&i| at_bound[i]).map(|&i| x[i]).sum();
        rhs[nf + b] = 1.0 - held;
        for &i in idx {
            if let Some(r) = pos(i) {
                a[r * m + nf + b] = 1.0;
                a[(nf + b) * m + r] = 1.0;
            }
        }
    }
    let sol = solve_dense(a, rhs, m);
    let mut out = x.to_vec();
    for (r, &i) in free.iter().enumerate() {
        out[i] = sol[r];
    }
    // KKT: within bounds; held entries: ∇Φ_i + ν_b ≥ 0 at the lower bound, ≤ 0 at the upper (ν = the block's
    // multiplier, sol[nf + b])
    let (lo, hi) = (so.lower(), so.upper());
    let mut ok = out
        .iter()
        .enumerate()
        .all(|(i, &v)| v >= lo[i] - 1e-12 && v <= hi[i] + 1e-12);
    for (b, idx) in blocks.iter().enumerate() {
        for &i in idx {
            if at_bound[i] {
                let gi = g0[i] + (0..n).map(|j| h[i * n + j] * out[j]).sum::<f64>() + sol[nf + b];
                let gscale = 1e-8 * (1.0 + g0[i].abs());
                if (x[i] - lo[i]).abs() <= (hi[i] - x[i]).abs() {
                    ok &= gi >= -gscale;
                } else {
                    ok &= gi <= gscale;
                }
            }
        }
    }
    (out, ok)
}

#[test]
fn newton_reaches_the_dense_kkt_solution_where_spg_stalls() {
    // λ far below the fit's curvature (λ̂ → 0): the fit's weakly curved directions on the sums stall SPG
    for (seed, f) in [(11u64, 1e-9), (11, 1e-8), (29, 1e-9), (29, 1e-8)] {
        let so = quadratic(seed);
        let n = so.n_vars();
        let mut sw = so.workspace();
        let (h, _) = dense_hessian(&so, (0.0, 0.0));
        let hfit = (0..n).fold(0.0f64, |m, i| m.max(h[i * n + i]));
        let lam = (f * hfit, 0.0);
        let x0 = so.tile(&common::feasible_theta(&layer_spec(seed), seed + 7));
        let r = smooth_solve(
            &so,
            so.domain(),
            &x0,
            so.merit(lam),
            SPG_MAXITER,
            None,
            &mut sw,
        );
        assert_eq!(
            r.status,
            SpgStatus::MaxIter,
            "seed {seed}: SPG is expected to stall here"
        );
        let nr = refine(&so, &r.x, lam, None, &mut sw);
        assert_eq!(
            nr.status,
            SpgStatus::Converged,
            "seed {seed} λ/H {f:e}: {:?} pg {} tol {}",
            nr.status,
            nr.pg,
            nr.tol
        );
        assert!(nr.pg <= nr.tol && nr.newton_iterations <= 200);
        // at a bound to rounding, as the code's ε-active set has it (R91): within ε_mach·max(1, ‖x‖∞)
        let (lo, hi) = (so.lower(), so.upper());
        let xinf = nr.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let near = |a: f64, b: f64| (a - b).abs() <= f64::EPSILON * xinf.max(1.0);
        let at_bound: Vec<bool> = (0..n)
            .map(|i| near(nr.x[i], lo[i]) || near(nr.x[i], hi[i]))
            .collect();
        let (xr, kkt_ok) = dense_kkt(&so, lam, &nr.x, &at_bound);
        assert!(
            kkt_ok,
            "seed {seed}: the dense solution on Newton's active set is not a KKT point"
        );
        let err =
            nr.x.iter()
                .zip(&xr)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        // the gap Φ(x) − Φ(x_KKT) by S3's difference. x is known only to pg over the smallest curvature on the null
        // space, which is λ-small here; Φ is pinned: on the common face, by convexity, 0 ≤ Φ(x) − Φ* ≤ (∇Φ − ν)ᵀ(x −
        // x*) ≤ pg·‖x − x*‖₁ (∇Φ − ν, ν the block multipliers, is minus the unit projected-gradient step there)
        let dx: Vec<f64> = nr.x.iter().zip(&xr).map(|(a, b)| a - b).collect();
        let gap = so.delta(&xr, &dx, lam, &mut sw).phi;
        eprintln!(
            "seed {seed} λ/H {f:e}: n {n}, SPG pg {:.2e} after {} it; Newton {} it, pg {:.2e} <= {:.2e}, \
             |x - x_KKT| {err:.1e}, Φ - Φ_KKT {gap:.1e}",
            r.pg, r.iterations, nr.newton_iterations, nr.pg, nr.tol
        );
        let l1: f64 = dx.iter().map(|v| v.abs()).sum();
        let round = 1e-15 * nr.phi.abs().max(1.0);
        assert!(
            gap >= -round && gap <= nr.pg * l1 + round,
            "seed {seed}: Φ − Φ_KKT = {gap:e}, pg·‖Δx‖₁ = {:e}",
            nr.pg * l1
        );
    }
}

#[test]
fn newton_reaches_the_floor_where_rounding_limits_spg() {
    // λ far above the fit's curvature: the A9 verdict is pg ≤ max(tol, PG_FLOOR) (amendment 5)
    for seed in [11u64, 29] {
        let so = quadratic(seed);
        let n = so.n_vars();
        let mut sw = so.workspace();
        let (h, _) = dense_hessian(&so, (0.0, 0.0));
        let hfit = (0..n).fold(0.0f64, |m, i| m.max(h[i * n + i]));
        let lam = (1e6 * hfit, 0.0);
        let x0 = so.tile(&common::feasible_theta(&layer_spec(seed), seed + 7));
        let r = smooth_solve(
            &so,
            so.domain(),
            &x0,
            so.merit(lam),
            SPG_MAXITER,
            None,
            &mut sw,
        );
        let xi = |x: &[f64]| x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let floor = |x: &[f64]| 2.220446049250313e-16 * xi(x) * lam.0 * hess_inf(&so);
        assert!(
            r.pg > r.tol.max(floor(&r.x)),
            "seed {seed}: SPG is expected to fail A9 here"
        );
        let nr = refine(&so, &r.x, lam, None, &mut sw);
        eprintln!(
            "seed {seed} λ/H 1e6: SPG pg {:.2e}; Newton {} it ({:?}), pg {:.2e} <= max({:.2e}, {:.2e})",
            r.pg,
            nr.newton_iterations,
            nr.status,
            nr.pg,
            nr.tol,
            floor(&nr.x)
        );
        assert!(
            nr.pg <= nr.tol.max(floor(&nr.x)),
            "seed {seed}: Newton pg {:e}",
            nr.pg
        );
    }
}

fn layer_spec(seed: u64) -> ptmweight_core::problem::LayerSpec {
    let mut spec = layer(seed, 4, 5, 7, false);
    for c in &mut spec.components {
        c.truncate(1);
    }
    spec
}
