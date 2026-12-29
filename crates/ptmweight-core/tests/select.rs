//! Task 9d: the chosen point of the front (cv, knee), its band and the edges' variation (spec §6 Selection).
#![cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt;
use ptmweight_core::presets::{tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, Front, FrontSettings};
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::smooth::select::{
    band, cv_scores, drop_time, folds, interpolate, knee, select, variation, SelectRule,
};
use ptmweight_core::solve::{solve_static, Solution};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

struct Run {
    so: SmoothObjective,
    fit: StaticFit,
    sol: Solution,
    front: Front,
}

fn tfopt_run(extra: &str) -> Run {
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &fixtures().join("tfopt/smooth_files")).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let mut so =
        SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap();
    let best = sol.selected();
    let f = front(
        &mut so,
        &best.x,
        best.kkt.passed,
        &FrontSettings::tfopt(&cfg),
        None,
    );
    Run {
        so,
        fit,
        sol,
        front: f,
    }
}

#[test]
fn a_layer_without_a_time_loses_that_column_and_is_padded_again() {
    let r = tfopt_run("weight_time_max_points = 4");
    let l = r.so.objective().layer();
    let m = 2;
    let f = l.without_time(m);
    assert_eq!(f.t, l.t - 1);
    assert_eq!(f.tp % 4, 0);
    assert!(f.tp >= f.t);
    let mut times = l.times.clone();
    times.remove(m);
    assert_eq!(f.times, times);
    for k in 0..l.n_targets() {
        let kept: Vec<f64> = (0..l.t)
            .filter(|&i| i != m)
            .map(|i| l.y[k * l.tp + i])
            .collect();
        assert_eq!(&f.y[k * f.tp..k * f.tp + f.t], kept.as_slice());
        assert!(f.y[k * f.tp + f.t..(k + 1) * f.tp]
            .iter()
            .all(|&v| v == 0.0));
    }
    let nc = l.component_names.len();
    for c in 0..nc {
        let kept: Vec<f64> = (0..l.t)
            .filter(|&i| i != m)
            .map(|i| l.x[c * l.tp + i])
            .collect();
        assert_eq!(&f.x[c * f.tp..c * f.tp + f.t], kept.as_slice());
    }
}

#[test]
fn a_fold_keeps_the_full_designs_tau() {
    let r = tfopt_run("weight_time_max_points = 4");
    for m in folds(r.so.n_times()) {
        let fo = r.so.fold(m, &r.fit.geometry).unwrap();
        let mut tau = r.so.tau().to_vec();
        tau.remove(m);
        assert_eq!(fo.tau(), tau.as_slice(), "fold {m}");
        assert_eq!(fo.n_times(), r.so.n_times() - 1);
    }
    assert_eq!(folds(6), vec![1, 2, 3, 4]);
}

#[test]
fn the_static_point_has_no_variation_and_each_step_counts() {
    let r = tfopt_run("weight_time_max_points = 8");
    let p0 = &r.front.points[0];
    assert!(variation(&r.so, &p0.theta)
        .iter()
        .all(|&(tv, mx)| tv == 0.0 && mx == 0.0));
    let t = r.so.n_times();
    let mut x = p0.theta.clone();
    // α of edge 0 steps up by 0.1 at t₂ and back at t₄ (feasibility does not matter here)
    let (i2, i4) = (r.so.index_at(0, 2), r.so.index_at(0, 4.min(t - 1)));
    for m in 2..4.min(t - 1) {
        x[r.so.index_at(0, m)] += 0.1;
    }
    let _ = (i2, i4);
    let v = variation(&r.so, &x)[0];
    assert!(
        (v.0 - 0.2).abs() < 1e-12 && (v.1 - 0.1).abs() < 1e-12,
        "{v:?}"
    );
}

#[test]
fn the_knee_is_farthest_below_the_chord_among_kkt_points() {
    let r = tfopt_run("");
    let f = &r.front;
    let k = knee(f);
    assert!(f.points[k].kkt_passed);
    let free = f.free.1 + f.free.2;
    let d = |i: usize| 1.0 - (f.points[i].f_alpha + f.points[i].f_beta) / free - f.points[i].u;
    for (i, p) in f.points.iter().enumerate() {
        if p.kkt_passed {
            assert!(
                d(i) <= d(k),
                "point {i} lies farther below the chord than the knee {k}"
            );
        }
    }
    // a convex front's knee is an interior point, neither λ = ∞ nor the free end
    assert!(d(k) > 0.0);
}

#[test]
fn cross_validation_scores_every_point_and_chooses_the_lowest() {
    let r = tfopt_run("weight_time_max_points = 12");
    let cv = cv_scores(
        &r.so,
        &r.front,
        &r.fit.geometry,
        &r.fit.rule,
        &r.sol.selected().x,
    )
    .unwrap();
    assert_eq!(cv.len(), r.front.points.len());
    let nf = folds(r.so.n_times()).len();
    for (i, c) in cv.iter().enumerate() {
        assert_eq!(c.folds.len(), nf);
        assert!(c.score.is_finite() && c.score >= 0.0, "point {i}: {c:?}");
        assert!(
            (c.score - c.folds.iter().sum::<f64>() / nf as f64).abs() <= 1e-15 * c.score.max(1.0)
        );
    }
    let s = select(
        &r.so,
        &r.front,
        SelectRule::Cv,
        &r.fit.geometry,
        &r.fit.rule,
        &r.sol,
    );
    assert_eq!(s.rule, SelectRule::Cv);
    assert_eq!(s.cv, cv);
    let best = cv
        .iter()
        .enumerate()
        .filter(|(i, _)| r.front.points[*i].kkt_passed)
        .map(|(_, c)| c.score)
        .fold(f64::INFINITY, f64::min);
    assert_eq!(cv[s.index].score, best);
    assert!(r.front.points[s.index].kkt_passed);
}

#[test]
fn the_band_holds_the_chosen_point_and_the_static_band_comes_from_the_static_starts() {
    let r = tfopt_run("weight_time_max_points = 12");
    for i in [0, 1, r.front.points.len() - 1] {
        let (lo, hi, n) = band(&r.so, &r.front, i, &r.sol);
        let th = &r.front.points[i].theta;
        assert!(n >= 1, "point {i}: the selected start counts");
        for k in 0..th.len() {
            assert!(lo[k] <= th[k] && th[k] <= hi[k], "point {i} entry {k}");
        }
    }
    let accepted = r.sol.outcomes.iter().filter(|o| o.accepted).count();
    let (_, _, n0) = band(&r.so, &r.front, 0, &r.sol);
    assert!(n0 >= 1 && n0 <= accepted + 1, "{n0} of {accepted}");
}

#[test]
fn knee_selection_runs_no_refit() {
    let r = tfopt_run("weight_time_max_points = 12");
    let s = select(
        &r.so,
        &r.front,
        SelectRule::Knee,
        &r.fit.geometry,
        &r.fit.rule,
        &r.sol,
    );
    assert_eq!(s.rule, SelectRule::Knee);
    assert!(s.cv.is_empty());
    assert_eq!(s.index, knee(&r.front));
}

#[test]
fn weights_linear_in_tau_are_recovered_at_the_left_out_time() {
    let r = tfopt_run("weight_time_max_points = 4 \nweight_time_vary = \"alpha_beta\"");
    let so = &r.so;
    let tau = so.tau();
    let np = so.objective().layer().n_params();
    // θ_p(t) = a_p + c_p·τ: any values, the interpolation is linear algebra
    let mut x = vec![0.0; so.n_vars()];
    for p in 0..np {
        for m in 0..so.n_times() {
            x[so.index_at(p, m)] = 0.1 + 0.01 * p as f64 + (0.3 - 0.02 * p as f64) * tau[m];
        }
    }
    for m in folds(so.n_times()) {
        let fo = so.fold(m, &r.fit.geometry).unwrap();
        let xf = drop_time(so, &fo, &x, m);
        let th = interpolate(&fo, &xf, m, tau);
        let mut want = vec![0.0; np];
        so.theta_at(&x, m, &mut want);
        for p in 0..np {
            assert!(
                (th[p] - want[p]).abs() <= 1e-15,
                "fold {m} parameter {p}: {} vs {}",
                th[p],
                want[p]
            );
        }
    }
}
