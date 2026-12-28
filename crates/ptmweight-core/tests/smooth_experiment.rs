//! EXPERIMENT (A9 investigation, not a gate): the common-shift step at large λ and tightened SPG stops at small λ.
//! Writes gates/results/experiment_a9.json. Run: cargo test -p ptmweight-core --release --test smooth_experiment
#![cfg(not(target_arch = "wasm32"))]
#[path = "smooth.rs"]
#[allow(dead_code)]
mod smooth_cases;

use ptmweight_core::smooth::front::{front, polish, FrontPoint, Source};
use ptmweight_core::smooth::objective::{SmoothObjective, Vary};
use ptmweight_core::smooth::shift::solve_alternating;
use ptmweight_core::smooth::spg::{spg_tol, SpgResult, SPG_MAXITER};
use smooth_cases::{cpu, gate_cases};
use std::time::Instant;

const CHUNK: usize = 2000;

fn lam(so: &SmoothObjective, l: f64) -> (f64, f64) {
    match so.vary() {
        Vary::AlphaBeta => (l, l),
        Vary::Alpha => (l, 0.0),
    }
}

fn row(g: f64, r: &SpgResult, s: f64) -> serde_json::Value {
    serde_json::json!({"g": g, "pg": r.pg, "tol": r.tol, "pass": r.pg <= r.tol, "status": r.status.as_str(),
        "iterations": r.iterations, "wall_s": s})
}

/// ‖∇F_var‖∞ at x (F_var = F_α, plus F_β when β varies: the constrained quantity of the polish).
fn grad_var_inf(so: &SmoothObjective, x: &[f64]) -> f64 {
    let mut g = vec![0.0; x.len()];
    so.variation(x, (1.0, 1.0), Some(&mut g));
    g.iter().fold(0.0f64, |a, v| a.max(v.abs()))
}

#[test]
fn experiment_a9() {
    let mut cases = Vec::new();
    for c in gate_cases() {
        let so = &c.so;
        let mut sw = so.workspace();
        let f0 = c
            .fit
            .objective
            .value(&c.theta, &mut c.fit.objective.workspace());
        let mut grid = c.settings.lambda_grid.clone();
        grid.sort_by(|a, b| b.total_cmp(a));
        // 1. warm-start chains along the path: plain SPG vs alternating full SPG / common-shift SPG
        let (mut xp, mut xa) = (so.tile(&c.theta), so.tile(&c.theta));
        let mut path = Vec::new();
        for &g in &grid {
            let l = lam(so, g * f0);
            let t = Instant::now();
            let rp = so.solve(&xp, l, &mut sw);
            let sp = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let ra = solve_alternating(so, &xa, l, SPG_MAXITER, CHUNK, &mut sw);
            let sa = t.elapsed().as_secs_f64();
            path.push(serde_json::json!({"plain": row(g, &rp, sp), "shift": row(g, &ra, sa)}));
            eprintln!(
                "{} g {g:.0e} plain {:.2e} {} it {} {sp:.2}s | shift {:.2e} {} it {} {sa:.2}s",
                c.name.lines().next().unwrap(),
                rp.pg / rp.tol,
                rp.status.as_str(),
                rp.iterations,
                ra.pg / ra.tol,
                ra.status.as_str(),
                ra.iterations
            );
            xp = rp.x;
            xa = ra.x;
        }
        // the front's own points: failing gap fills rerun with the alternation at their final λ from their θ
        let fr = front(so, &c.theta, c.kkt, &c.settings);
        let mut gaps = Vec::new();
        for p in fr
            .points
            .iter()
            .filter(|p| p.source == Source::GapFill && !p.kkt_passed)
        {
            let l = (p.lambda_alpha, p.lambda_beta);
            let t = Instant::now();
            let ra = solve_alternating(so, &p.theta, l, SPG_MAXITER, CHUNK, &mut sw);
            let s = t.elapsed().as_secs_f64();
            eprintln!(
                "  gap lam/F {:.2e} -> shift {:.2e} {} it {}",
                p.lambda_alpha / f0,
                ra.pg / ra.tol,
                ra.status.as_str(),
                ra.iterations
            );
            gaps.push(serde_json::json!({"lambda_rel": p.lambda_alpha / f0, "shift": row(p.lambda_alpha / f0, &ra, s)}));
        }
        // 2. small λ: points whose polish multiplier misses 1e-4·λ
        let mut small = Vec::new();
        for p in fr.points.iter().skip(1).filter(|p| p.kkt_passed) {
            let Some(q) = polish(so, p, &c.settings) else {
                continue;
            };
            if q.passed {
                continue;
            }
            let l = (p.lambda_alpha, p.lambda_beta);
            let sel = &p.starts[p.selected_start.unwrap()];
            let gv = grad_var_inf(so, &p.theta);
            let tight = 1e-5 * p.lambda_alpha * gv;
            let t = Instant::now();
            let r = spg_tol(
                so.domain(),
                &p.theta,
                |x, g, sw| so.eval(x, l, g, sw).phi,
                SPG_MAXITER,
                Some(tight),
                &mut sw,
            );
            let s = t.elapsed().as_secs_f64();
            let mut p2: FrontPoint = p.clone();
            p2.fit = so.eval(&r.x, l, None, &mut sw).fit;
            p2.theta = r.x.clone();
            let q2 = polish(so, &p2, &c.settings);
            let rel2 = q2.as_ref().map(|q| q.mu_rel_err);
            eprintln!("  small lam/F {:.1e}: tol/|gFvar| {:.2e} vs 1e-4 lam {:.2e}; rel {:.2e}; tight target {:.2e} reached pg {:.2e} {} it {} rel {:?}",
                p.lambda_alpha / f0, sel.pg_tol / gv, 1e-4 * p.lambda_alpha, q.mu_rel_err, tight, r.pg,
                r.status.as_str(), r.iterations, rel2);
            small.push(serde_json::json!({
                "lambda_rel": p.lambda_alpha / f0, "lambda": p.lambda_alpha, "source": p.source.as_str(),
                "grad_Fvar_inf": gv, "spg_pg": sel.pg, "spg_tol": sel.pg_tol,
                "resolution_tol_over_gradFvar": sel.pg_tol / gv, "rule_1e-4_lambda": 1e-4 * p.lambda_alpha,
                "spg_pg_over_gradFvar": sel.pg / gv,
                "mu_rel_err": q.mu_rel_err, "polish_nit": q.nit,
                "tight_target": tight, "tight_pg": r.pg, "tight_status": r.status.as_str(),
                "tight_iterations": r.iterations, "tight_wall_s": s, "tight_mu_rel_err": rel2,
                "tight_polish_nit": q2.as_ref().map(|q| q.nit),
            }));
        }
        cases.push(serde_json::json!({"case": c.name, "F_static": f0, "path": path, "gap_fills": gaps, "small_lambda": small}));
    }
    let v = serde_json::json!({"experiment": "A9 investigation (not a gate)", "cpu": cpu(), "chunk": CHUNK,
        "max_iter": SPG_MAXITER, "cases": cases});
    let path = format!(
        "{}/../../gates/results/experiment_a9.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::write(path, serde_json::to_string_pretty(&v).unwrap() + "\n").unwrap();
}
