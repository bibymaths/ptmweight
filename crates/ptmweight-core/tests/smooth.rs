//! Tasks 9b, 9c: SPG, the continuation front, gap fill and polish on the invented fixtures of both presets.
//! Gates A7 (λ = ∞ equals static tiled) and A9 (front KKT, polish multipliers) write gates/results/.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use std::path::{Path, PathBuf};

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, polish, Front, FrontSettings};
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::solve::solve_static;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// A smooth case: the smooth objective, the static solution, its KKT verdict and the front settings.
pub struct Case {
    pub name: String,
    pub so: SmoothObjective,
    pub fit: StaticFit,
    pub theta: Vec<f64>,
    pub kkt: bool,
    pub settings: FrontSettings,
}

fn finish(name: String, fit: StaticFit, wt: &ptmweight_core::config::WeightTimeConfig, settings: FrontSettings) -> Case {
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt).unwrap();
    Case {
        name,
        so,
        theta: best.x.clone(),
        kkt: best.kkt.passed,
        fit,
        settings,
    }
}

pub fn kinopt_case(extra: &str) -> Case {
    let text = format!(
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap()).unwrap().0;
    let inputs = kinopt::read_files(&cfg, &fixtures().join("kinopt/smooth_files")).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    finish(format!("kinopt {extra}"), fit, &cfg.weight_time, FrontSettings::kinopt(&cfg))
}

pub fn tfopt_case(extra: &str) -> Case {
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap()).unwrap().0;
    let inputs = tfopt::read_files(&cfg, &fixtures().join("tfopt/example_files/data")).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    finish(format!("tfopt {extra}"), fit, &cfg.weight_time, FrontSettings::tfopt(&cfg))
}

fn summary(c: &Case, f: &Front) {
    eprintln!("{}: n_vars {} F_static {:e}", c.name, c.so.n_vars(), f.f_static);
    for p in &f.points {
        let it: Vec<String> = p
            .starts
            .iter()
            .map(|s| format!("{}:{}/{:.1e}", s.status.as_str(), s.iterations, s.pg / s.pg_tol))
            .collect();
        eprintln!(
            "  {:?} lam {:e} eps {:e} fit {:e} kkt {} {:?}",
            p.source,
            p.lambda_alpha,
            p.eps(),
            p.fit,
            p.kkt_passed,
            it
        );
    }
}

#[test]
fn explore() {
    let which = std::env::var("EXPLORE").unwrap_or_default();
    for c in gate_cases().into_iter().filter(|c| which.is_empty() || c.name.contains(&which)) {
        let t0 = std::time::Instant::now();
        let f = front(&c.so, &c.theta, c.kkt, &c.settings);
        eprintln!("front {:.2}s", t0.elapsed().as_secs_f64());
        summary(&c, &f);
        let t0 = std::time::Instant::now();
        for p in &f.points {
            if let Some(pl) = polish(&c.so, p, &c.settings) {
                eprintln!("   polish lam {:e} mu {:e} rel {:e} conv {} nit {}", p.lambda_alpha, pl.mu, pl.mu_rel_err, pl.converged, pl.nit);
            }
        }
        eprintln!("polish {:.2}s", t0.elapsed().as_secs_f64());
    }
}

/// The fixture cases of gates A7 and A9: both presets, both `weight_time_vary`, both metrics, TFOpt's default loss 5
/// (L1 prox) and the example's loss 0, KinOpt's default (weighted) and base losses.
fn gate_cases() -> Vec<Case> {
    vec![
        kinopt_case(""),
        kinopt_case("weight_time_vary = \"alpha_beta\""),
        kinopt_case("loss_type = \"base\"\nweight_time_metric = \"linear\""),
        tfopt_case(""),
        tfopt_case("weight_time_vary = \"alpha_beta\""),
        tfopt_case("loss_type = 0\nprediction_transform = \"none\"\nweight_time_metric = \"linear\""),
    ]
}

fn cpu() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("model name")).map(|l| l[l.find(':').unwrap() + 2..].to_string()))
        .unwrap_or_default()
}

fn write(name: &str, v: &serde_json::Value) {
    let path = format!("{}/../../gates/results/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap() + "\n").unwrap();
}

/// Gates A7 and A9 on the fixtures (one run of each front serves both).
#[test]
fn gates_a7_a9() {
    let (mut a7, mut a9) = (Vec::new(), Vec::new());
    let (mut a7_fail, mut a9_fail) = (Vec::new(), Vec::new());
    for c in gate_cases() {
        let clock = std::time::Instant::now();
        let f = front(&c.so, &c.theta, c.kkt, &c.settings);
        let front_s = clock.elapsed().as_secs_f64();
        // A7: the λ = ∞ point is the static solution tiled, bit for bit, with F_α = F_β = 0 and F_fit = F_static
        let p0 = &f.points[0];
        let tiled = c.so.tile(&c.theta);
        let mut ws = c.fit.objective.workspace();
        let f_static = c.fit.objective.value(&c.theta, &mut ws);
        let t = c.so.n_times();
        let mut tile_ok = p0.theta.iter().zip(&tiled).all(|(a, b)| a.to_bits() == b.to_bits());
        for (p, v) in c.theta.iter().enumerate() {
            for m in 0..t {
                let i = if p >= c.so.objective().layer().n_alpha() && c.so.vary() == ptmweight_core::smooth::objective::Vary::Alpha {
                    c.so.index(p, None)
                } else {
                    c.so.index(p, Some(m))
                };
                tile_ok &= p0.theta[i].to_bits() == v.to_bits();
            }
        }
        let ok7 = tile_ok
            && p0.lambda_alpha == f64::INFINITY
            && p0.f_alpha == 0.0
            && p0.f_beta == 0.0
            && p0.fit.to_bits() == f_static.to_bits();
        if !ok7 {
            a7_fail.push(c.name.clone());
        }
        a7.push(serde_json::json!({
            "case": c.name, "n_vars": c.so.n_vars(), "times": t, "theta_bits_equal_static_tiled": tile_ok,
            "lambda": "inf", "F_alpha": p0.f_alpha, "F_beta": p0.f_beta, "F_fit": p0.fit, "F_static": f_static,
            "F_fit_bits_equal_F_static": p0.fit.to_bits() == f_static.to_bits(), "static_kkt_passed": c.kkt,
            "pass": ok7,
        }));
        // A9: every finite point passes the projected-gradient test; polished points |μ − λ| ≤ 1e-4 λ
        let mut rows = Vec::new();
        let mut ok9 = true;
        for p in f.points.iter().skip(1) {
            let sel = &p.starts[p.selected_start.unwrap()];
            let pl = polish(&c.so, p, &c.settings);
            let pass = p.kkt_passed && pl.as_ref().is_none_or(|q| q.passed);
            ok9 &= pass;
            rows.push(serde_json::json!({
                "source": p.source.as_str(), "lambda_alpha": p.lambda_alpha, "lambda_beta": p.lambda_beta,
                "eps": p.eps(), "F_fit": p.fit, "pg": sel.pg, "pg_tol": sel.pg_tol, "kkt_passed": p.kkt_passed,
                "spg_status": sel.status.as_str(), "spg_iterations": sel.iterations,
                "starts_passed": p.starts.iter().filter(|s| s.kkt_passed).count(), "starts": p.starts.len(),
                "gap_fill_converged": p.gap_fill.as_ref().map(|g| g.converged),
                "polish_mu": pl.as_ref().map(|q| q.mu), "polish_mu_rel_err": pl.as_ref().map(|q| q.mu_rel_err),
                "polish_converged": pl.as_ref().map(|q| q.converged), "polish_passed": pl.as_ref().map(|q| q.passed),
                "pass": pass,
            }));
        }
        if !ok9 {
            a9_fail.push(c.name.clone());
        }
        a9.push(serde_json::json!({
            "case": c.name, "n_vars": c.so.n_vars(), "F_static": f.f_static, "front_wall_s_info": front_s,
            "points": rows, "pass": ok9,
        }));
    }
    let hw = cpu();
    write("a7_smooth.json", &serde_json::json!({
        "gate": "A7", "status": if a7_fail.is_empty() { "pass" } else { "fail" }, "cpu": hw,
        "rule": "the lambda = inf point equals the static solution tiled over t bit for bit; F_alpha = F_beta = 0",
        "cases": a7, "failures": a7_fail,
    }));
    write("a9_smooth_kkt.json", &serde_json::json!({
        "gate": "A9", "status": if a9_fail.is_empty() { "pass" } else { "fail" }, "cpu": hw,
        "rule": "every finite front point: ||P(theta - grad Phi) - theta||_inf <= 1e-9 max(1, ||grad Phi||_inf); \
                 polished points: |mu_SLSQP - lambda| <= 1e-4 lambda",
        "cases": a9, "failures": a9_fail,
    }));
    assert!(a7_fail.is_empty(), "A7 fails: {a7_fail:?}");
    assert!(a9_fail.is_empty(), "A9 fails: {a9_fail:?}");
}
