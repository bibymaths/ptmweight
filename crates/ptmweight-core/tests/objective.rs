//! Task 3: objective and analytic gradient (scalar reference) against an independent dense implementation of the
//! Python formulas (tests/common), num-dual and central differences. Gate A2 writes gates/results/a2_gradient.json.
mod common;

use common::{feasible_theta, layer, reference, Rng};
use num_dual::Dual64;
use ptmweight_core::config::{KinoptLoss, TfoptLoss, Transform};
use ptmweight_core::objective::{LossKind, Objective, ObjectiveSettings};
use ptmweight_core::problem::{Layer, LayerSpec};

fn all_settings() -> Vec<ObjectiveSettings> {
    let mut out = Vec::new();
    let losses: Vec<LossKind> = [
        KinoptLoss::Base,
        KinoptLoss::Weighted,
        KinoptLoss::Softl1,
        KinoptLoss::Cauchy,
        KinoptLoss::Arctan,
    ]
    .into_iter()
    .map(LossKind::Kinopt)
    .chain((0..7).map(|i| LossKind::Tfopt(TfoptLoss::from_code(i).unwrap())))
    .collect();
    for loss in losses {
        for transform in [Transform::None, Transform::Clip, Transform::Softplus] {
            for pen in 0..4 {
                out.push(ObjectiveSettings {
                    loss,
                    transform,
                    alpha_uniform: (pen == 1 || pen == 3).then_some(0.7),
                    beta_uniform: (pen == 2 || pen == 3).then_some(1.3),
                    derivative: (pen == 3).then_some(0.4),
                    alpha_prior: None,
                });
            }
        }
    }
    out
}

fn rel_close(got: f64, want: f64, rel: f64, floor: f64) -> bool {
    (got - want).abs() <= (rel * want.abs()).max(floor)
}

fn check_value(spec: &LayerSpec, set: &ObjectiveSettings, th: &[f64]) {
    let obj = Objective::new(Layer::new(spec.clone()).unwrap(), set.clone()).unwrap();
    let mut ws = obj.workspace();
    let f = obj.value(th, &mut ws);
    let want: f64 = reference(spec, set, th);
    assert!(rel_close(f, want, 1e-13, 0.0), "{set:?}: {f} vs {want}");
    let mut g = vec![0.0; th.len()];
    let f2 = obj.value_grad(th, &mut g, &mut ws);
    assert_eq!(f.to_bits(), f2.to_bits(), "value and value_grad differ");
}

#[test]
fn value_matches_python_formulas() {
    for (i, set) in all_settings().iter().enumerate() {
        let bs = i % 2 == 1 && set.alpha_uniform.is_none();
        let spec = layer(10 + i as u64, 7, 5, 6, bs);
        let th = feasible_theta(&spec, 99 + i as u64);
        check_value(&spec, set, &th);
    }
}

#[test]
fn prior_terms() {
    let spec = layer(5, 6, 4, 5, false);
    let n_edges: usize = spec.edges.iter().map(|e| e.len()).sum();
    let mean: Vec<f64> = (0..n_edges)
        .map(|q| if q % 2 == 0 { 0.3 } else { f64::NAN })
        .collect();
    let set = ObjectiveSettings {
        loss: LossKind::Kinopt(KinoptLoss::Base),
        transform: Transform::None,
        alpha_uniform: Some(0.5),
        beta_uniform: None,
        derivative: None,
        alpha_prior: Some((2.0, mean)),
    };
    check_value(&spec, &set, &feasible_theta(&spec, 3));
}

/// Gradient check over every loss × transform × penalty, at random feasible points and at the kinks.
#[test]
fn gate_a2_gradient() {
    let (mut worst_dual, mut worst_fd, mut entries, mut kink_entries) =
        (0.0f64, 0.0f64, 0usize, 0usize);
    let mut failures = Vec::new();
    let (mut fd_floor_only, mut fd_floor_max_g, mut fd_floor_max_abs_err) =
        (0usize, 0.0f64, 0.0f64);
    for (i, set) in all_settings().iter().enumerate() {
        for point in 0..3 {
            let bs = point == 1 && set.alpha_uniform.is_none();
            let spec = layer(1000 + 7 * i as u64 + point, 6, 5, 7, bs);
            let mut th = feasible_theta(&spec, 5000 + i as u64 * 3 + point);
            let mut spec = spec;
            if point == 2 {
                // kinks. clip: target 0 gets z = b0 = 0 exactly (its regulators' series are 0, its baseline share 0),
                // so ∂F/∂b0 passes through clip'(0). abs: a zero residual (target 1, time 2, MAE). L1: a zero β.
                spec.baseline_share = set.alpha_uniform.is_none();
                th = feasible_theta(&spec, 5000 + i as u64 * 3 + point);
                for &j in &spec.edges[0].clone() {
                    for v in &mut spec.components[j] {
                        v.1.iter_mut().for_each(|x| *x = 0.0);
                    }
                }
                let n_edges: usize = spec.edges.iter().map(|e| e.len()).sum();
                if spec.baseline_share {
                    let moved = th[n_edges];
                    th[n_edges] = 0.0;
                    th[0] += moved;
                }
                if let Some(pos) =
                    (0..spec.components.len()).find(|&j| spec.components[j].len() > 1)
                {
                    let start = Layer::new(spec.clone()).unwrap().beta_ptr[pos];
                    let v = th[start];
                    th[start] = 0.0;
                    th[start + 1] += v;
                }
                let obj = Objective::new(Layer::new(spec.clone()).unwrap(), set.clone()).unwrap();
                let mut ws = obj.workspace();
                let tp = obj.layer().tp;
                let pred = obj.prediction(&th, &mut ws).to_vec();
                spec.observed[1][2] = pred[tp + 2];
                if spec.baseline_share && set.transform != Transform::Softplus {
                    assert_eq!(pred[0], 0.0, "kink z = 0 not reached");
                }
            }
            let obj = Objective::new(Layer::new(spec.clone()).unwrap(), set.clone()).unwrap();
            let mut ws = obj.workspace();
            let mut g = vec![0.0; th.len()];
            obj.value_grad(&th, &mut g, &mut ws);
            let h = 1e-6;
            for q in 0..th.len() {
                let dual: Vec<Dual64> = th
                    .iter()
                    .enumerate()
                    .map(|(p, &v)| Dual64::new(v, if p == q { 1.0 } else { 0.0 }))
                    .collect();
                let want = reference(&spec, set, &dual).eps;
                let err = (g[q] - want).abs() / want.abs().max(1e-14);
                entries += 1;
                kink_entries += (point == 2) as usize;
                if !rel_close(g[q], want, 1e-12, 1e-14) {
                    failures.push(format!(
                        "{set:?} point {point} entry {q}: {} vs num-dual {want}",
                        g[q]
                    ));
                }
                worst_dual = worst_dual.max(if want.abs() > 1e-14 { err } else { 0.0 });
                if point < 2 {
                    let (mut up, mut dn) = (th.clone(), th.clone());
                    up[q] += h;
                    dn[q] -= h;
                    let fd = (obj.value(&up, &mut ws) - obj.value(&dn, &mut ws)) / (2.0 * h);
                    if !rel_close(g[q], fd, 1e-6, 1e-9) {
                        failures.push(format!(
                            "{set:?} point {point} entry {q}: {} vs central {fd}",
                            g[q]
                        ));
                    }
                    if fd.abs() > 1e-9 {
                        worst_fd = worst_fd.max((g[q] - fd).abs() / fd.abs());
                    }
                    if !rel_close(g[q], fd, 1e-6, 0.0) {
                        fd_floor_only += 1;
                        fd_floor_max_g = fd_floor_max_g.max(g[q].abs());
                        fd_floor_max_abs_err = fd_floor_max_abs_err.max((g[q] - fd).abs());
                    }
                }
            }
        }
    }
    let status = if failures.is_empty() { "pass" } else { "fail" };
    let result = serde_json::json!({
        "gate": "A2", "status": status, "settings": all_settings().len(), "entries": entries,
        "kink_entries": kink_entries, "max_relative_vs_num_dual": worst_dual,
        "max_relative_vs_central_differences": worst_fd,
        "rule": "num-dual: |g - g_dual| <= max(1e-12 |g_dual|, 1e-14); central differences h = 1e-6: \
                 |g - g_fd| <= max(1e-6 |g_fd|, 1e-9)",
        "fd_entries_passing_only_by_the_floor": fd_floor_only,
        "fd_floor_entries_max_abs_gradient": fd_floor_max_g, "fd_floor_entries_max_abs_error": fd_floor_max_abs_err,
        "failures": failures.iter().take(20).collect::<Vec<_>>(), "n_failures": failures.len(),
    });
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../gates/results/a2_gradient.json"
    );
    std::fs::write(path, serde_json::to_string_pretty(&result).unwrap() + "\n").unwrap();
    assert!(
        failures.is_empty(),
        "{} failures, first: {:?}",
        failures.len(),
        failures.first()
    );
}

#[test]
fn weighted_loss_refuses_identical_sites() {
    let mut spec = layer(3, 3, 2, 4, false);
    let row = spec.observed[0].clone();
    spec.observed.iter_mut().for_each(|r| *r = row.clone());
    let set = ObjectiveSettings {
        loss: LossKind::Kinopt(KinoptLoss::Weighted),
        transform: Transform::None,
        alpha_uniform: None,
        beta_uniform: None,
        derivative: None,
        alpha_prior: None,
    };
    let e = Objective::new(Layer::new(spec).unwrap(), set).unwrap_err();
    assert_eq!(
        e,
        "the weighted loss needs sites that differ: all fitted sites have the same value at every time point (or \
         there is only one site). Use loss_type = \"base\""
    );
    let _ = Rng(0);
}

#[test]
fn penalty_terms_add_up_to_the_objective() {
    // each term is its part of F (the Summary rows of KinOpt, `penalties.terms`)
    let spec = layer(31, 6, 4, 6, false);
    let n_edges: usize = spec.edges.iter().map(|e| e.len()).sum();
    let th = feasible_theta(&spec, 8);
    let mean: Vec<f64> = (0..n_edges)
        .map(|q| if q % 3 == 0 { 0.4 } else { f64::NAN })
        .collect();
    let base = ObjectiveSettings {
        loss: LossKind::Kinopt(KinoptLoss::Base),
        transform: Transform::Softplus,
        alpha_uniform: None,
        beta_uniform: None,
        derivative: None,
        alpha_prior: None,
    };
    let f = |s: &ObjectiveSettings| {
        let o = Objective::new(Layer::new(spec.clone()).unwrap(), s.clone()).unwrap();
        let mut ws = o.workspace();
        (o.value(&th, &mut ws), o.terms(&th, &mut ws))
    };
    let (f0, t0) = f(&base);
    assert_eq!(t0, Default::default());
    let all = ObjectiveSettings {
        alpha_uniform: Some(0.7),
        beta_uniform: Some(1.3),
        derivative: Some(0.4),
        alpha_prior: Some((2.0, mean.clone())),
        ..base.clone()
    };
    let (fa, ta) = f(&all);
    // leave one out: the uniform-α penalty skips the sites with a prior, so its term depends on the prior
    let without = |s: ObjectiveSettings| fa - f(&s).0;
    let want = [
        without(ObjectiveSettings {
            alpha_uniform: None,
            ..all.clone()
        }),
        without(ObjectiveSettings {
            beta_uniform: None,
            ..all.clone()
        }),
        without(ObjectiveSettings {
            derivative: None,
            ..all.clone()
        }),
        // the prior's term does not depend on the others
        f(&ObjectiveSettings {
            alpha_prior: Some((2.0, mean)),
            ..base.clone()
        })
        .0 - f0,
    ];
    let got = [
        ta.alpha_uniform.unwrap(),
        ta.beta_uniform.unwrap(),
        ta.derivative.unwrap(),
        ta.alpha_prior.unwrap(),
    ];
    for (g, w) in got.iter().zip(want) {
        assert!(
            w > 1e-6 && (g - w).abs() <= 1e-12 * w.max(1.0),
            "{got:?} vs {want:?}"
        );
    }
    assert!((fa - f0 - got.iter().sum::<f64>()).abs() <= 1e-12);
    assert!(ta.tf_reg.is_none());
}

fn smooth_config(vary: &str) -> ptmweight_core::config::WeightTimeConfig {
    ptmweight_core::config::WeightTimeConfig {
        mode: ptmweight_core::config::FitMode::Smooth,
        vary: vary.into(),
        ..Default::default()
    }
}

/// A feasible Θ: θ(t) = θ_a + s_t (θ_b − θ_a) between two feasible points, s_t uniform in [0, 1) per time (β from
/// t₀ when shared), laid out by `common::smooth_index`. (Independent random θ(t) per t make |Φ| ≈ 20 through F_β, and
/// central differences at h = 1e-6 then carry ~1e-9 of round-off.)
fn smooth_point(spec: &LayerSpec, vary_beta: bool, seed: u64) -> Vec<f64> {
    let l = Layer::new(spec.clone()).unwrap();
    let (t, na, np) = (l.t, l.n_alpha(), l.n_params());
    let at = common::smooth_index(na, t, vary_beta);
    let n = na * t + (np - na) * if vary_beta { t } else { 1 };
    let mut x = vec![f64::NAN; n];
    let (a, b) = (
        feasible_theta(spec, seed),
        feasible_theta(spec, seed ^ 0xF00D),
    );
    let mut r = Rng(seed ^ 0xBEEF);
    for m in 0..t {
        let s = r.next();
        let th: Vec<f64> = a.iter().zip(&b).map(|(u, v)| u + s * (v - u)).collect();
        for p in 0..np {
            if p < na || vary_beta || m == 0 {
                x[at(p, m)] = th[p];
            }
        }
    }
    assert!(x.iter().all(|v| v.is_finite()));
    x
}

fn smooth_objective(
    spec: &LayerSpec,
    set: &ObjectiveSettings,
    vary: &str,
) -> ptmweight_core::smooth::objective::SmoothObjective {
    let obj = Objective::new(Layer::new(spec.clone()).unwrap(), set.clone()).unwrap();
    let g = ptmweight_core::solve::Geometry::new(obj.layer(), -4.0, 4.0);
    ptmweight_core::smooth::objective::SmoothObjective::new(obj, &g, &smooth_config(vary)).unwrap()
}

/// The smooth objective's gradient (spec §3.1 per t, F_α, F_β; ruling R30) against num-dual on an independent dense
/// reference and against central differences, with A2's tolerances, every loss × transform × penalty, both
/// `weight_time_vary`. The L1 term of loss 5 is the proximal step's: its gradient c·sign(x) is added here.
#[test]
fn smooth_gradient_matches_num_dual_and_central_differences() {
    let lam = (0.37, 0.21);
    let (mut entries, mut worst_dual, mut worst_fd, mut floor_only) =
        (0usize, 0.0f64, 0.0f64, 0usize);
    let mut failures = Vec::new();
    for (i, set) in all_settings().iter().enumerate() {
        for vary_beta in [false, true] {
            let bs = i % 2 == 1 && set.alpha_uniform.is_none();
            let spec = layer(7000 + i as u64, 5, 4, 5, bs);
            let so = smooth_objective(&spec, set, if vary_beta { "alpha_beta" } else { "alpha" });
            let x = smooth_point(&spec, vary_beta, 9000 + 3 * i as u64);
            assert_eq!(x.len(), so.n_vars());
            let tau = so.tau().to_vec();
            let mut sw = so.workspace();
            let mut g = vec![0.0; x.len()];
            let v = so.eval(&x, lam, Some(&mut g), &mut sw);
            let want_v: f64 = common::smooth_reference(&spec, set, vary_beta, &tau, &x, lam);
            if !rel_close(v.phi, want_v, 1e-13, 0.0) {
                failures.push(format!(
                    "{set:?} vary_beta {vary_beta}: value {} vs {want_v}",
                    v.phi
                ));
            }
            assert_eq!(
                so.eval(&x, lam, None, &mut sw),
                v,
                "value and value with gradient differ"
            );
            for (gi, (&c, &xi)) in g.iter_mut().zip(so.l1_weights().iter().zip(&x)) {
                *gi += c * if xi >= 0.0 { 1.0 } else { -1.0 };
            }
            let h = 1e-6;
            for q in 0..x.len() {
                let dual: Vec<Dual64> = x
                    .iter()
                    .enumerate()
                    .map(|(p, &v)| Dual64::new(v, if p == q { 1.0 } else { 0.0 }))
                    .collect();
                let want = common::smooth_reference(&spec, set, vary_beta, &tau, &dual, lam).eps;
                entries += 1;
                if !rel_close(g[q], want, 1e-12, 1e-14) {
                    failures.push(format!(
                        "{set:?} vary_beta {vary_beta} entry {q}: {} vs num-dual {want}",
                        g[q]
                    ));
                }
                if want.abs() > 1e-14 {
                    worst_dual = worst_dual.max((g[q] - want).abs() / want.abs());
                }
                let (mut up, mut dn) = (x.clone(), x.clone());
                up[q] += h;
                dn[q] -= h;
                let fd = (so.eval(&up, lam, None, &mut sw).phi
                    - so.eval(&dn, lam, None, &mut sw).phi)
                    / (2.0 * h);
                if !rel_close(g[q], fd, 1e-6, 1e-9) {
                    failures.push(format!(
                        "{set:?} vary_beta {vary_beta} entry {q}: {} vs central {fd}",
                        g[q]
                    ));
                }
                if fd.abs() > 1e-9 {
                    worst_fd = worst_fd.max((g[q] - fd).abs() / fd.abs());
                }
                floor_only += (!rel_close(g[q], fd, 1e-6, 0.0)) as usize;
            }
        }
    }
    eprintln!(
        "smooth gradient: {} settings x 2, {entries} entries, max rel vs num-dual {worst_dual:.3e}, max rel vs central \
         {worst_fd:.3e}, {floor_only} central entries pass only by the 1e-9 floor, {} failures",
        all_settings().len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} failures: {:?}",
        failures.len(),
        failures
    );
}

/// R30: F_fit(θ tiled over t) = F_static(θ) bit for bit, F_α = F_β = 0, and the gradient summed over t is the static
/// gradient.
#[test]
fn smooth_fit_of_a_tiled_point_is_the_static_objective() {
    for (i, set) in all_settings().iter().enumerate() {
        for vary in ["alpha", "alpha_beta"] {
            let bs = i % 2 == 0 && set.alpha_uniform.is_none();
            let spec = layer(300 + i as u64, 6, 5, 7, bs);
            let so = smooth_objective(&spec, set, vary);
            let th = feasible_theta(&spec, 77 + i as u64);
            let obj = so.objective();
            let mut ws = obj.workspace();
            let mut gs = vec![0.0; th.len()];
            let f = obj.value_grad(&th, &mut gs, &mut ws);
            let x = so.tile(&th);
            let mut sw = so.workspace();
            let mut g = vec![0.0; x.len()];
            let v = so.eval(&x, (1.0, 1.0), Some(&mut g), &mut sw);
            assert_eq!(v.fit.to_bits(), f.to_bits(), "{set:?} {vary}");
            assert_eq!(
                (v.f_alpha, v.f_beta, v.phi.to_bits()),
                (0.0, 0.0, f.to_bits())
            );
            for (gi, (&c, &xi)) in g.iter_mut().zip(so.l1_weights().iter().zip(&x)) {
                *gi += c * if xi >= 0.0 { 1.0 } else { -1.0 };
            }
            let t = obj.layer().t;
            for (p, &want) in gs.iter().enumerate() {
                let sum: f64 = if p >= obj.layer().n_alpha() && vary == "alpha" {
                    g[so.index(p, None)]
                } else {
                    (0..t).map(|m| g[so.index(p, Some(m))]).sum()
                };
                assert!(
                    rel_close(sum, want, 1e-12, 1e-14),
                    "{set:?} {vary} p {p}: {sum} vs {want}"
                );
            }
        }
    }
}
