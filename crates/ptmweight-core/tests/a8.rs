//! Gate A8 (synthetic recovery, ACCEPTANCE): on the invented layer of `synthetic::layer` the CV-selected α(t) has RMSE
//! ≤ 0.05 against the truth, the switching edges rank in the top quartile of the edges' total variation, and the
//! static RMSE is larger than the smooth one. Both presets, their defaults, `weight_time_mode = "smooth"`.
#![cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::time::Instant;

use ptmweight_core::config::{KinoptConfig, TfoptConfig, WeightTimeConfig};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, FrontSettings};
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::smooth::select::{select, variation, SelectRule};
use ptmweight_core::solve::solve_static;
use ptmweight_core::synthetic;
use serde_json::json;

const SEED: u64 = 1;
const RMSE_MAX: f64 = 0.05;

fn case(preset: &str) -> (StaticFit, WeightTimeConfig, FrontSettings) {
    let syn = synthetic::layer(SEED);
    let text = "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n";
    match preset {
        "kinopt" => {
            let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
                .unwrap()
                .0;
            let fit = kinopt_fit(&cfg, syn.layer, None).unwrap();
            (fit, cfg.weight_time.clone(), FrontSettings::kinopt(&cfg))
        }
        _ => {
            let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
                .unwrap()
                .0;
            let fit = tfopt_fit(&cfg, syn.layer).unwrap();
            (fit, cfg.weight_time.clone(), FrontSettings::tfopt(&cfg))
        }
    }
}

fn run(preset: &str) -> (bool, serde_json::Value) {
    let syn = synthetic::layer(SEED);
    let clock = Instant::now();
    let (fit, wt, settings) = case(preset);
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, &wt).unwrap();
    let f = front(&mut so, &best.x, best.kkt.passed, &settings, None);
    let s = select(
        &so,
        &f,
        SelectRule::parse(&wt.select),
        &fit.geometry,
        &fit.rule,
        &sol,
    );
    let wall = clock.elapsed().as_secs_f64();
    assert_eq!(s.rule, SelectRule::Cv);
    let p = &f.points[s.index];
    let t = so.n_times();
    let n_edges = synthetic::N_TARGETS * synthetic::N_REGULATORS;
    // RMSE of α over every edge and time: the chosen point, and the static solution tiled
    let (mut se_smooth, mut se_static) = (0.0, 0.0);
    for (k, ak) in syn.alpha.iter().enumerate() {
        for (j, akj) in ak.iter().enumerate() {
            let e = k * synthetic::N_REGULATORS + j;
            for (m, &truth) in akj.iter().enumerate() {
                se_smooth += (p.theta[so.index_at(e, m)] - truth).powi(2);
                se_static += (best.x[e] - truth).powi(2);
            }
        }
    }
    let n = (n_edges * t) as f64;
    let (rmse_smooth, rmse_static) = ((se_smooth / n).sqrt(), (se_static / n).sqrt());
    // rank of each switching edge by total variation (1 = largest; ties: the edge counts below every equal edge)
    let tv: Vec<f64> = variation(&so, &p.theta)[..n_edges]
        .iter()
        .map(|v| v.0)
        .collect();
    let quartile = n_edges.div_ceil(4);
    let ranks: Vec<usize> = (0..synthetic::N_TARGETS)
        .map(|k| {
            let e = k * synthetic::N_REGULATORS + syn.switching[k];
            tv.iter().filter(|&&v| v >= tv[e]).count()
        })
        .collect();
    let top = ranks.iter().all(|&r| r <= quartile);
    let pass = rmse_smooth <= RMSE_MAX && top && rmse_static > rmse_smooth;
    (
        pass,
        json!({
            "preset": preset, "seed": SEED, "sigma": syn.sigma, "pass": pass,
            "rmse_smooth": rmse_smooth, "rmse_static": rmse_static, "rmse_max": RMSE_MAX,
            "switching_tv_ranks": ranks, "quartile": quartile, "n_edges": n_edges,
            "selected": {"index": s.index, "lambda_hat_alpha": p.lambda_hat_alpha, "source": p.source.as_str(),
                         "kkt_passed": p.kkt_passed, "cv_score": s.cv.get(s.index).map(|c| c.score)},
            "n_points": f.points.len(), "cv_refits_not_kkt": s.cv.iter().map(|c| c.refits_not_kkt).sum::<usize>(),
            "static_kkt_passed": best.kkt.passed, "wall_s": wall,
        }),
    )
}

#[test]
fn gate_a8() {
    let (pk, k) = run("kinopt");
    let (pt, tf) = run("tfopt");
    let pass = pk && pt;
    let out = json!({
        "gate": "A8", "status": if pass { "pass" } else { "fail" }, "cases": [k, tf],
        "command": "cargo test -p ptmweight-core --release --test a8",
    });
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../gates/results/a8_synthetic.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    assert!(pass, "{}", serde_json::to_string_pretty(&out).unwrap());
}

#[test]
fn the_synthetic_truth_is_on_the_simplex_and_switches_once() {
    let syn = synthetic::layer(SEED);
    assert_eq!(syn.layer.times.len(), 10);
    assert_eq!(syn.layer.targets.len(), 12);
    assert_eq!(syn.layer.regulators.len(), 6);
    for (k, a) in syn.alpha.iter().enumerate() {
        for m in 0..10 {
            let s: f64 = a.iter().map(|e| e[m]).sum();
            assert!((s - 1.0).abs() < 1e-14, "target {k} time {m}: {s}");
        }
        let sw = &a[syn.switching[k]];
        assert_eq!(sw[0], 0.05);
        assert!((sw[9] - 0.55).abs() < 1e-15);
        assert!(sw.windows(2).all(|w| w[1] >= w[0]));
    }
    assert!(syn.sigma > 0.0);
    assert!(syn.layer.observed.iter().flatten().all(|&v| v > 0.0));
}
