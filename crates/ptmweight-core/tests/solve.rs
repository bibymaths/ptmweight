//! Task 5: RNG, feasible geometry and starts, KKT verdict, SLSQP per start, acceptance and selection.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use common::{feasible_theta, layer};
use ptmweight_core::config::{InitStrategy, KinoptLoss, TfoptLoss, Transform};
use ptmweight_core::objective::{LossKind, Objective, ObjectiveSettings};
use ptmweight_core::problem::{Layer, LayerSpec};
use ptmweight_core::rng::SplitMix;
use ptmweight_core::solve::kkt::{kkt, Multipliers};
use ptmweight_core::solve::{
    kinopt_starts, solve_static, tfopt_starts, Geometry, Rule, StartOutcome,
};

fn settings(loss: LossKind, transform: Transform) -> ObjectiveSettings {
    ObjectiveSettings {
        loss,
        transform,
        alpha_uniform: None,
        beta_uniform: None,
        derivative: None,
        alpha_prior: None,
    }
}

/// A layer whose observed series is the model at a feasible θ*, so min F = 0.
fn exact(seed: u64, baseline_share: bool) -> (LayerSpec, Vec<f64>) {
    let mut spec = layer(seed, 5, 4, 7, baseline_share);
    let theta = feasible_theta(&spec, seed + 1);
    let obj = Objective::new(
        Layer::new(spec.clone()).unwrap(),
        settings(LossKind::Kinopt(KinoptLoss::Base), Transform::None),
    )
    .unwrap();
    let mut ws = obj.workspace();
    let tp = obj.layer().tp;
    let yhat = obj.prediction(&theta, &mut ws).to_vec();
    for (k, row) in spec.observed.iter_mut().enumerate() {
        let n = row.len();
        row.copy_from_slice(&yhat[k * tp..k * tp + n]);
    }
    (spec, theta)
}

#[test]
fn rng_streams_are_keyed_and_reproducible() {
    let draw = |seed, key| {
        let mut r = SplitMix::new(seed, key);
        (0..1000).map(|_| r.uniform()).collect::<Vec<_>>()
    };
    assert_eq!(draw(7, [1, 2, 0, 0]), draw(7, [1, 2, 0, 0]));
    assert_ne!(draw(7, [1, 2, 0, 0]), draw(7, [1, 3, 0, 0]));
    assert_ne!(draw(7, [1, 2, 0, 0]), draw(8, [1, 2, 0, 0]));
    let u = draw(1, [0; 4]);
    assert!(u.iter().all(|&v| v > 0.0 && v < 1.0));
    let mean = u.iter().sum::<f64>() / 1000.0;
    assert!((mean - 0.5).abs() < 0.05, "{mean}");
    let mut r = SplitMix::new(3, [0; 4]);
    let z: Vec<f64> = (0..20000).map(|_| r.normal()).collect();
    let m = z.iter().sum::<f64>() / z.len() as f64;
    let v = z.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / z.len() as f64;
    assert!(m.abs() < 0.03 && (v - 1.0).abs() < 0.05, "{m} {v}");
}

#[test]
fn geometry_groups_bounds_projection_and_decode() {
    let spec = layer(11, 6, 5, 4, true);
    let l = Layer::new(spec.clone()).unwrap();
    let g = Geometry::new(&l, -4.0, 4.0);
    assert!(g.check_sums().is_ok());
    // every parameter in exactly one group
    let mut seen = vec![0; l.n_params()];
    for (idx, target) in &g.groups {
        assert_eq!(*target, 1.0);
        for &i in idx {
            seen[i] += 1;
        }
    }
    assert!(seen.iter().all(|&c| c == 1));
    assert!((0..l.n_alpha()).all(|i| g.lower[i] == 0.0 && g.upper[i] == 1.0));
    assert!((l.n_alpha()..l.n_params()).all(|i| g.lower[i] == -4.0 && g.upper[i] == 4.0));
    let feasible = |x: &[f64]| {
        g.groups
            .iter()
            .all(|(idx, t)| (idx.iter().map(|&i| x[i]).sum::<f64>() - t).abs() < 1e-12)
            && x.iter().zip(&g.lower).all(|(v, lo)| v >= lo)
            && x.iter().zip(&g.upper).all(|(v, hi)| v <= hi)
    };
    let mut r = SplitMix::new(5, [0; 4]);
    for _ in 0..50 {
        let x: Vec<f64> = (0..l.n_params())
            .map(|_| 10.0 * r.uniform() - 5.0)
            .collect();
        let p = g.project(&x);
        assert!(feasible(&p), "{p:?}");
        assert!(g.violation_max(&p) < 1e-12);
        let z: Vec<f64> = (0..g.dimension()).map(|_| r.uniform()).collect();
        assert!(feasible(&g.decode(&z)));
    }
    // a feasible point projects onto itself
    let th = feasible_theta(&spec, 3);
    let p = g.project(&th);
    assert!(th.iter().zip(&p).all(|(a, b)| (a - b).abs() < 1e-12));
    // tfopt's refusal when a group cannot reach its sum
    let multi = Layer::new(layer(2, 3, 4, 4, false)).unwrap();
    assert_eq!(
        Geometry::new(&multi, 0.6, 4.0).check_sums().unwrap_err(),
        "Infeasible group sum under configured bounds"
    );
}

#[test]
fn starts_follow_each_preset() {
    let l = Layer::new(layer(4, 6, 5, 4, false)).unwrap();
    let g = Geometry::new(&l, -4.0, 4.0);
    for strategy in [
        InitStrategy::Hybrid,
        InitStrategy::Jitter,
        InitStrategy::Uniform,
    ] {
        let s = kinopt_starts(&g, 64, 20260115, 1234, strategy, 0.1);
        assert_eq!(s.len(), 64);
        assert_eq!(s, kinopt_starts(&g, 64, 20260115, 1234, strategy, 0.1));
        // inside the box, not projected
        for x in &s {
            assert!(x.iter().zip(&g.lower).all(|(v, lo)| v >= lo));
            assert!(x.iter().zip(&g.upper).all(|(v, hi)| v <= hi));
        }
        assert!(s.iter().any(|x| g.violation_max(x) > 1e-3));
    }
    let s = tfopt_starts(&g, 16, 0, 123, 0.3, 0.1);
    assert_eq!(s.len(), 16);
    assert!(s.iter().all(|x| g.violation_max(x) < 1e-12));
    assert_ne!(s[0], s[1]);
    // start 0 is x0 itself (decoded from uniform(0.25, 0.75)), projected
    let s1 = tfopt_starts(&g, 1, 0, 999, 0.3, 0.1);
    assert_eq!(s1[0], s[0]);
}

#[test]
fn kkt_verdicts() {
    // two parameters in one group (x0 + x1 = 1), bounds [0, 1]
    let groups = vec![(vec![0, 1], 1.0)];
    let (lo, hi) = (vec![0.0, 0.0], vec![1.0, 1.0]);
    // interior: ∇f = (c, c) is stationary with λ = −c
    let r = kkt(
        &[0.3, 0.3],
        &[0.4, 0.6],
        &groups,
        &lo,
        &hi,
        Multipliers::Estimated,
    );
    assert!(r.passed && r.stationarity < 1e-15, "{r:?}");
    let r = kkt(
        &[0.3, 0.31],
        &[0.4, 0.6],
        &groups,
        &lo,
        &hi,
        Multipliers::Estimated,
    );
    assert!(!r.passed && (r.stationarity - 0.005).abs() < 1e-12, "{r:?}");
    // x0 at its lower bound with ∂f/∂x0 > ∂f/∂x1: a bound multiplier closes it
    let r = kkt(
        &[0.5, 0.2],
        &[0.0, 1.0],
        &groups,
        &lo,
        &hi,
        Multipliers::Estimated,
    );
    assert!(r.passed, "{r:?}");
    // … but not the other way round
    let r = kkt(
        &[0.2, 0.5],
        &[0.0, 1.0],
        &groups,
        &lo,
        &hi,
        Multipliers::Estimated,
    );
    assert!(!r.passed, "{r:?}");
    // solver multipliers in basin's sign (∇f + Aᵀλ = 0): λ = −0.3 passes, λ = +0.3 does not
    let r = kkt(
        &[0.3, 0.3],
        &[0.4, 0.6],
        &groups,
        &lo,
        &hi,
        Multipliers::Solver(&[-0.3]),
    );
    assert!(r.passed, "{r:?}");
    let r = kkt(
        &[0.3, 0.3],
        &[0.4, 0.6],
        &groups,
        &lo,
        &hi,
        Multipliers::Solver(&[0.3]),
    );
    assert!(!r.passed && (r.stationarity - 0.6).abs() < 1e-12, "{r:?}");
    // kinopt's kkt_verdict: the solver's multipliers fail, estimated ones pass
    let r = kkt(
        &[0.3, 0.3],
        &[0.4, 0.6],
        &groups,
        &lo,
        &hi,
        Multipliers::SolverThenEstimated(&[0.3]),
    );
    assert!(r.passed, "{r:?}");
    // stationarity is relative to max(1, ‖∇f‖∞) and primal feasibility is checked
    let r = kkt(
        &[30.0, 30.00002],
        &[0.4, 0.6],
        &groups,
        &lo,
        &hi,
        Multipliers::Estimated,
    );
    assert!(r.passed && r.stationarity < 1e-5, "{r:?}");
    let r = kkt(
        &[0.3, 0.3],
        &[0.4, 0.6 + 1e-9],
        &groups,
        &lo,
        &hi,
        Multipliers::Estimated,
    );
    assert!(!r.passed && r.primal > 1e-10, "{r:?}");
}

fn check_exact(rule: &Rule, starts: Vec<Vec<f64>>, obj: &Objective, g: &Geometry) {
    let sol = solve_static(obj, g, starts, rule);
    let best: &StartOutcome = sol.selected();
    assert!(best.accepted, "{best:?}");
    // SLSQP stops when the objective changes by less than its accuracy
    let acc = match rule {
        Rule::Kinopt { accuracy, .. } => *accuracy,
        Rule::Tfopt { tol, .. } => *tol,
    };
    assert!(best.fun < acc, "{}", best.fun);
    assert!(best.kkt.passed && best.max_residual <= 1e-10);
    assert!(sol.warning.is_none());
}

#[test]
fn kinopt_multistart_reaches_the_exact_fit() {
    for bs in [false, true] {
        let (spec, _) = exact(21, bs);
        let obj = Objective::new(
            Layer::new(spec).unwrap(),
            settings(LossKind::Kinopt(KinoptLoss::Base), Transform::None),
        )
        .unwrap();
        let g = Geometry::new(obj.layer(), -4.0, 4.0);
        let starts = kinopt_starts(&g, 8, 1, 2, InitStrategy::Hybrid, 0.1);
        let rule = Rule::Kinopt {
            accuracy: 1e-12,
            maxiter: 20000,
        };
        check_exact(&rule, starts, &obj, &g);
    }
}

#[test]
fn tfopt_multistart_reaches_the_exact_fit_and_polishes() {
    let (spec, _) = exact(33, true);
    let obj = Objective::new(
        Layer::new(spec).unwrap(),
        settings(LossKind::Tfopt(TfoptLoss::Mse), Transform::Clip),
    )
    .unwrap();
    let g = Geometry::new(obj.layer(), -4.0, 4.0);
    let starts = tfopt_starts(&g, 8, 0, 123, 0.3, 0.1);
    let rule = Rule::Tfopt {
        tol: 1e-10,
        maxiter: 20000,
        feasibility_tol: 1e-8,
        acceptance_tol: 1e-10,
    };
    let sol = solve_static(&obj, &g, starts, &rule);
    assert!(sol.polish.is_some());
    check_exact(&rule, tfopt_starts(&g, 8, 0, 123, 0.3, 0.1), &obj, &g);
}

#[test]
fn selection_without_an_accepted_start_warns() {
    // one iteration cannot converge: nothing is accepted, the fallback rule selects and says so
    let (spec, _) = exact(5, false);
    let obj = Objective::new(
        Layer::new(spec).unwrap(),
        settings(LossKind::Kinopt(KinoptLoss::Base), Transform::None),
    )
    .unwrap();
    let g = Geometry::new(obj.layer(), -4.0, 4.0);
    let starts = kinopt_starts(&g, 4, 1, 2, InitStrategy::Uniform, 0.1);
    let sol = solve_static(
        &obj,
        &g,
        starts,
        &Rule::Kinopt {
            accuracy: 1e-12,
            maxiter: 1,
        },
    );
    assert!(sol.outcomes.iter().all(|o| !o.accepted && !o.success));
    let w = sol.warning.as_ref().unwrap();
    assert_eq!(
        w.message,
        "No start passed the acceptance rule (converged, residuals <= 1e-10, KKT conditions passed); \
         selecting by the objective among the feasible starts."
    );
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let (spec, _) = exact(8, true);
    let obj = Objective::new(
        Layer::new(spec).unwrap(),
        settings(LossKind::Tfopt(TfoptLoss::ElasticNet), Transform::Clip),
    )
    .unwrap();
    let g = Geometry::new(obj.layer(), -4.0, 4.0);
    let rule = Rule::Tfopt {
        tol: 1e-10,
        maxiter: 20000,
        feasibility_tol: 1e-8,
        acceptance_tol: 1e-10,
    };
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let s = solve_static(&obj, &g, tfopt_starts(&g, 12, 0, 123, 0.3, 0.1), &rule);
            s.outcomes
                .iter()
                .chain(s.polish.iter())
                .map(|o| {
                    (
                        o.fun.to_bits(),
                        o.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(0));
}

#[test]
fn py_g_matches_python() {
    use ptmweight_core::warning::py_g;
    let cases = [
        (1e-10, "1e-10"),
        (1e-05, "1e-05"),
        (0.0001, "0.0001"),
        (123456789.0, "1.23457e+08"),
        (0.5, "0.5"),
        (1e-08, "1e-08"),
        (100000.0, "100000"),
        (1e6, "1e+06"),
        (-2.5e-7, "-2.5e-07"),
        (1234.5678, "1234.57"),
        (0.0, "0"),
    ];
    for (v, want) in cases {
        assert_eq!(py_g(v), want, "{v}");
    }
}

#[test]
fn fixed_grad_inf_is_the_gradient_of_the_fixed_betas() {
    // ∂F/∂β of a single-component regulator = d/ds F with its series scaled by s, at s = 1; the baseline's β scales
    // every b. Central differences; the TFOpt regularisation adds s·(λ1 + 2λ2) on β = 1.
    for (loss, bs, only_baseline) in [
        (LossKind::Kinopt(KinoptLoss::Base), false, false),
        (LossKind::Kinopt(KinoptLoss::Base), true, false),
        (LossKind::Kinopt(KinoptLoss::Base), true, true),
        (LossKind::Tfopt(TfoptLoss::ElasticNet), false, false),
    ] {
        let mut spec = layer(17, 5, 4, 6, bs);
        if only_baseline {
            // every regulator gets a second component: the baseline is the only fixed β
            for c in spec.components.iter_mut().filter(|c| c.len() == 1) {
                let extra: Vec<f64> = c[0].1.iter().map(|v| 0.5 * v + 0.1).collect();
                c.push((format!("{}_x", c[0].0), extra));
            }
        }
        let th = feasible_theta(&spec, 9);
        let f = |spec: &LayerSpec, th: &[f64]| {
            let o = Objective::new(
                Layer::new(spec.clone()).unwrap(),
                settings(loss, Transform::None),
            )
            .unwrap();
            let mut ws = o.workspace();
            o.value(th, &mut ws)
        };
        let obj = Objective::new(
            Layer::new(spec.clone()).unwrap(),
            settings(loss, Transform::None),
        )
        .unwrap();
        let pen = match loss {
            LossKind::Tfopt(_) => obj.penalty_scale() * (1e-6 + 2.0 * 1e-6),
            _ => 0.0,
        };
        let h = 1e-6;
        let mut want = 0.0f64;
        let mut want_each: Vec<(usize, f64)> = Vec::new();
        let mut want_base = None;
        for j in 0..spec.components.len() {
            if spec.components[j].len() == 1 {
                let scaled = |s: f64| {
                    let mut sp = spec.clone();
                    sp.components[j][0].1.iter_mut().for_each(|v| *v *= s);
                    f(&sp, &th)
                };
                let d = (scaled(1.0 + h) - scaled(1.0 - h)) / (2.0 * h) + pen;
                want_each.push((j, d));
                want = want.max(d.abs());
            }
        }
        if bs {
            let na = obj.layer().n_alpha();
            let ne = obj.layer().edge_reg.len();
            let scaled = |s: f64| {
                let mut t = th.clone();
                t[ne..na].iter_mut().for_each(|v| *v *= s);
                f(&spec, &t)
            };
            let d = (scaled(1.0 + h) - scaled(1.0 - h)) / (2.0 * h) + pen;
            want_base = Some(d);
            want = want.max(d.abs());
        }
        let mut ws = obj.workspace();
        let (each, base) = obj.fixed_grad(&th, &mut ws);
        assert_eq!(each.len(), want_each.len());
        for ((j, g), (wj, w)) in each.iter().zip(&want_each) {
            assert!(
                j == wj && (g - w).abs() <= 1e-7 * w.abs().max(1e-3),
                "{loss:?} regulator {j}: {g} vs {w}"
            );
        }
        assert_eq!(base.is_some(), want_base.is_some());
        if let (Some(g), Some(w)) = (base, want_base) {
            assert!(
                (g - w).abs() <= 1e-7 * w.abs().max(1e-3),
                "{loss:?} baseline: {g} vs {w}"
            );
        }
        let got = obj.fixed_grad_inf(&th, &mut ws);
        assert!(
            want > 1e-3 && (got - want).abs() <= 1e-7 * want,
            "{loss:?} {bs}: {got} vs {want}"
        );
    }
}

#[test]
fn kkt_detail_reports_the_multipliers() {
    use ptmweight_core::solve::kkt::kkt_detail;
    // x0 at its lower bound, x1 free, x2 at its upper bound (its own group, target 1): λ, μ_l, μ_u close ∇f + Aᵀλ − μ_l + μ_u = 0
    let groups = vec![(vec![0, 1], 1.0), (vec![2], 1.0)];
    let (lo, hi) = (vec![0.0, 0.0, -4.0], vec![1.0, 1.0, 1.0]);
    let (g, x) = ([0.5, 0.2, -0.7], [0.0, 1.0, 1.0]);
    let d = kkt_detail(&g, &x, &groups, &lo, &hi, Multipliers::Estimated, 0.7);
    assert!(d.report.passed && !d.report.solver, "{:?}", d.report);
    assert_eq!(d.active_lower, vec![0]);
    assert_eq!(d.active_upper, vec![1, 2]);
    // x1 = 1 is at its upper bound as well, with a zero multiplier
    for i in 0..3 {
        let lam = if i < 2 { d.lambda[0] } else { d.lambda[1] };
        assert!(
            (g[i] + lam - d.mu_lower[i] + d.mu_upper[i]).abs() < 1e-12,
            "coordinate {i}: {d:?}"
        );
    }
    assert!(d.mu_lower.iter().chain(&d.mu_upper).all(|&m| m >= 0.0));
    assert_eq!(
        (d.mu_lower[2], d.mu_upper[0]),
        (0.0, 0.0),
        "only active bounds carry a multiplier"
    );
    // the solver's multipliers are used as given (basin's sign), the bound ones from the rest
    let d = kkt_detail(
        &g,
        &x,
        &groups,
        &lo,
        &hi,
        Multipliers::Solver(&[-0.2, 0.7]),
        0.7,
    );
    assert!(d.report.solver && d.report.passed);
    assert_eq!(d.lambda, vec![-0.2, 0.7]);
    assert_eq!(
        d.report,
        kkt(&g, &x, &groups, &lo, &hi, Multipliers::Solver(&[-0.2, 0.7]))
    );
}
