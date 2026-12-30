//! Gate A8 (synthetic recovery, ACCEPTANCE): on the invented layer of `synthetic::layer` the CV-selected α(t) has RMSE
//! ≤ 0.05 against the truth, the switching edges rank in the top quartile of the edges' total variation, and the
//! static RMSE is larger than the smooth one. Both presets, their defaults, `weight_time_mode = "smooth"`. The layer
//! meets R104's recoverability rule (tests below); the R97 layer, which does not, is `synthetic::r97`.
#![cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::time::Instant;

use ptmweight_core::config::{KinoptConfig, TfoptConfig, WeightTimeConfig};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, FrontSettings};
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::smooth::select::{select, variation, SelectRule};
use ptmweight_core::solve::solve_static;
use ptmweight_core::synthetic::{self, Design, Synthetic};
use serde_json::json;

const SEED: u64 = 1;
const RMSE_MAX: f64 = 0.05;

fn case(
    preset: &str,
    syn: &Synthetic,
    extra: &str,
) -> (StaticFit, WeightTimeConfig, FrontSettings) {
    let syn = syn.clone();
    let text = format!(
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n{extra}"
    );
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

/// The front of a layer and its α RMSE against the truth at each point.
fn front_rmse(preset: &str, syn: &Synthetic) -> Vec<f64> {
    let (fit, wt, settings) = case(preset, syn, "");
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, &wt).unwrap();
    let f = front(&mut so, &best.x, best.kkt.passed, &settings, None);
    f.points
        .iter()
        .map(|p| {
            let (mut se, mut n, mut e) = (0.0, 0.0, 0);
            for ak in &syn.alpha {
                for akj in ak {
                    for (m, &truth) in akj.iter().enumerate() {
                        se += (p.theta[so.index_at(e, m)] - truth).powi(2);
                        n += 1.0;
                    }
                    e += 1;
                }
            }
            (se / n).sqrt()
        })
        .collect()
}

fn run(preset: &str, extra: &str) -> (bool, serde_json::Value) {
    let syn = synthetic::layer(SEED);
    let clock = Instant::now();
    let (fit, wt, settings) = case(preset, &syn, extra);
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
    let n_edges = syn.n_edges();
    // the first edge of each target
    let first: Vec<usize> = syn
        .alpha
        .iter()
        .scan(0, |e, a| {
            let f = *e;
            *e += a.len();
            Some(f)
        })
        .collect();
    // RMSE of α over every edge and time: the chosen point, and the static solution tiled
    let (mut se_smooth, mut se_static) = (0.0, 0.0);
    for (k, ak) in syn.alpha.iter().enumerate() {
        for (j, akj) in ak.iter().enumerate() {
            let e = first[k] + j;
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
            let e = first[k] + syn.switching[k];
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
    let (pk, k) = run("kinopt", "");
    let (pt, tf) = run("tfopt", "");
    let pass = pk && pt;
    let out = json!({
        "gate": "A8", "status": if pass { "pass" } else { "fail" }, "cases": [k, tf],
        "command": "cargo test -p ptmweight-core --release --test a8",
    });
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../gates/results/a8_synthetic.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    assert!(pass, "{}", serde_json::to_string_pretty(&out).unwrap());
}

/// A8-L1 (amendment 10): the same layer in L1 mode, reported only (no pass rule: the layer was designed for the L2
/// penalty, R105). `pass` in a case is what A8's rule would give.
#[test]
fn report_a8_l1() {
    let l1 = "weight_time_variation = \"l1\"\n";
    let (_, k) = run("kinopt", l1);
    let (_, tf) = run("tfopt", l1);
    let out = json!({
        "gate": "A8-L1", "status": "reported (no pass rule)", "cases": [k, tf],
        "cpu": std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| s.lines()
            .find(|l| l.starts_with("model name")).map(|l| l[l.find(':').unwrap() + 2..].to_string())),
        "command": "cargo test -p ptmweight-core --release --test a8 report_a8_l1",
    });
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../gates/results/a8_synthetic_l1.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
}

#[test]
fn the_synthetic_truth_is_on_the_simplex_and_switches_once() {
    let syn = synthetic::layer(SEED);
    assert_eq!(syn.layer.times.len(), 10);
    assert_eq!(syn.layer.targets.len(), 12);
    assert_eq!(syn.layer.regulators.len(), 6);
    assert_eq!(syn.n_edges(), 48);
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

/// R104 (a) and (b) for a design: its condition number, and per preset the best α RMSE over the front of its noiseless
/// layer.
fn recoverability(d: &Design) -> serde_json::Value {
    let mut quiet = d.clone();
    quiet.noise = 0.0;
    let syn = synthetic::build(&quiet, SEED);
    let best = |p: &str| {
        front_rmse(p, &syn)
            .into_iter()
            .fold(f64::INFINITY, f64::min)
    };
    let cond = synthetic::condition(d);
    let (k, t) = (best("kinopt"), best("tfopt"));
    json!({"condition": cond, "condition_max": COND_MAX, "best_front_rmse": {"kinopt": k, "tfopt": t},
           "rmse_max": ORACLE_MAX, "n_edges": syn.n_edges(),
           "pass": cond <= COND_MAX && k <= ORACLE_MAX && t <= ORACLE_MAX})
}

const COND_MAX: f64 = 10.0;
const ORACLE_MAX: f64 = RMSE_MAX / 5.0;

/// R104: the A8 layer meets the recoverability rule; the R97 layer's result is reported beside it.
#[test]
fn the_a8_layer_is_recoverable() {
    let a8 = recoverability(&synthetic::design());
    let r97 = recoverability(&synthetic::r97_design());
    let out = json!({
        "rule": "R104", "a8": a8, "r97": r97,
        "command": "cargo test -p ptmweight-core --release --test a8 the_a8_layer_is_recoverable",
    });
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../gates/results/a8_recoverability.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    assert_eq!(
        a8["pass"],
        true,
        "{}",
        serde_json::to_string_pretty(&out).unwrap()
    );
}
