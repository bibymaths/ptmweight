//! Gates A7 and A9 on a study (Pinto2023): `smooth_study <kinopt|tfopt> <study folder> [<settings as TOML>]` runs the
//! static solve, the smooth front (weight_time_mode = "smooth", the other settings the study's or the defaults) and
//! the polish of every finite point, and prints the A7/A9 verdicts with wall times as JSON.
use std::path::Path;
use std::time::Instant;

use ptmweight_core::config::{KinoptConfig, TfoptConfig, WeightTimeConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, polish, FrontSettings};
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::solve::solve_static;
use serde_json::json;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (preset, folder) = (args[0].as_str(), Path::new(&args[1]));
    let mut table: toml::Table = match preset {
        "kinopt" => kinopt::study_settings(folder).unwrap().unwrap_or_default(),
        _ => toml::Table::new(),
    };
    table.insert("weight_time_mode".into(), "smooth".into());
    if let Some(s) = args.get(2) {
        table.extend(s.parse::<toml::Table>().expect("settings"));
    }
    let clock = Instant::now();
    let (fit, wt, settings): (StaticFit, WeightTimeConfig, FrontSettings) = match preset {
        "kinopt" => {
            let (cfg, _) = KinoptConfig::from_toml_table(&table).unwrap();
            let i = kinopt::read_study(folder, None, &cfg).unwrap();
            let fit = kinopt_fit(&cfg, i.layer, i.alpha_prior.as_deref()).unwrap();
            (fit, cfg.weight_time.clone(), FrontSettings::kinopt(&cfg))
        }
        _ => {
            let (cfg, _) = TfoptConfig::from_toml_table(&table).unwrap();
            let condition = table.get("condition").and_then(|v| v.as_str());
            let i =
                tfopt::read_study(folder, condition, &cfg).unwrap_or_else(|e| panic!("{}", e.0));
            let fit = tfopt_fit(&cfg, i.layer).unwrap();
            (fit, cfg.weight_time.clone(), FrontSettings::tfopt(&cfg))
        }
    };
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let static_s = clock.elapsed().as_secs_f64();
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, &wt).unwrap();
    let clock = Instant::now();
    let f = front(&mut so, &best.x, best.kkt.passed, &settings, None);
    let front_s = clock.elapsed().as_secs_f64();
    // A7
    let p0 = &f.points[0];
    let tiled = so.tile(&best.x);
    let f_static = fit.objective.value(&best.x, &mut fit.objective.workspace());
    let tile_ok = p0
        .theta
        .iter()
        .zip(&tiled)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let a7 =
        tile_ok && p0.f_alpha == 0.0 && p0.f_beta == 0.0 && p0.fit.to_bits() == f_static.to_bits();
    // A9
    let clock = Instant::now();
    let mut rows = Vec::new();
    let mut a9 = true;
    for p in f.points.iter().skip(1) {
        let sel = &p.starts[p.selected_start.unwrap()];
        let pl = polish(&so, p, &settings);
        let pass = p.kkt_status.passed() && pl.as_ref().is_none_or(|q| q.passed);
        a9 &= pass;
        rows.push(json!({
            "source": p.source.as_str(), "lambda_hat_alpha": p.lambda_hat_alpha,
            "lambda_hat_beta": p.lambda_hat_beta, "lambda_alpha": p.lambda_alpha, "lambda_beta": p.lambda_beta,
            "eps_alpha": p.eps_alpha, "eps_beta": p.eps_beta, "F_fit": p.fit, "u": p.u, "v_alpha": p.v_alpha,
            "v_beta": p.v_beta, "pg": sel.pg, "pg_tol": sel.pg_tol, "pg_floor": sel.pg_floor, "pg_eff": sel.pg_eff(),
            "kkt_passed": p.kkt_passed, "kkt_status": p.kkt_status.as_str(), "spg_status": sel.status.as_str(), "iterations": sel.iterations,
            "newton_iterations": sel.newton_iterations, "selected_start": sel.start_id,
            "starts_passed": p.starts.iter().filter(|s| s.kkt_passed).count(), "starts": p.starts.len(),
            "gap_fill_converged": p.gap_fill.as_ref().map(|g| g.converged),
            "polish_multipliers": pl.as_ref().map(|q| q.multipliers.iter().map(|m| json!({
                "component": m.component, "lambda": m.lambda, "mu": m.mu, "mu_slsqp": m.mu_slsqp,
                "rel_err": m.rel_err, "passed": m.passed})).collect::<Vec<_>>()),
            "multiplier_residual": pl.as_ref().map(|q| q.residual),
            "multiplier_residual_tol": pl.as_ref().map(|q| q.residual_tol),
            "slsqp_fit_drop": pl.as_ref().map(|q| q.fit_drop), "slsqp_fit_drop_tol": pl.as_ref().map(|q| q.fit_drop_tol),
            "slsqp_theta_move": pl.as_ref().map(|q| q.theta_move),
            "slsqp_theta_move_tol": pl.as_ref().map(|q| q.theta_move_tol),
            "slsqp_confirmed": pl.as_ref().map(|q| q.confirmed),
            "polish_passed": pl.as_ref().map(|q| q.passed),
            "pass": pass,
        }));
    }
    let polish_s = clock.elapsed().as_secs_f64();
    let out = json!({
        "preset": preset, "n_vars": so.n_vars(), "times": so.n_times(), "F_static": f_static,
        "static_kkt_passed": best.kkt.passed, "A7": if a7 { "pass" } else { "fail" },
        "A9": if a9 { "pass" } else { "fail" }, "static_wall_s": static_s, "front_wall_s": front_s,
        "polish_wall_s": polish_s, "C_fit": f.scales.c_fit, "C_alpha": f.scales.c_alpha,
        "C_beta": f.scales.c_beta, "S": f.scales.s, "n_points": f.points.len(),
        "reached_max_points": f.reached_max_points, "unresolved_pairs": f.unresolved,
        "dominated_before_resolve": f.dominated_before, "resolved_points": f.resolved,
        "still_dominated": f.dominated, "pairs_over_tol_after_resolve": f.over_tol,
        "points_u_negative": f.points.iter().filter(|p| p.u < 0.0).count(),
        "points_with_newton": f.points.iter().filter(|p| p.selected().is_some_and(|s| s.newton_iterations > 0)).count(),
        "fills": f.points.iter().filter(|p| p.gap_fill.is_some()).count(),
        "a9_failing_points": rows.iter().filter(|r| !r["pass"].as_bool().unwrap()).count(),
        "warnings": f.warnings.iter().map(|w| w.message.clone()).collect::<Vec<_>>(), "points": rows,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
