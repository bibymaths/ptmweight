//! Tasks 9b, 9c: SPG, the adaptive front (spec §6 S1–S6), fills and polish on the invented fixtures of both presets.
//! Gates A7 (λ = ∞ equals static tiled) and A9 (front KKT, polish multipliers) write gates/results/.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use std::path::{Path, PathBuf};

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, polish, select, FrontSettings, SmoothStart};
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

fn finish(
    name: String,
    fit: StaticFit,
    wt: &ptmweight_core::config::WeightTimeConfig,
    settings: FrontSettings,
) -> Case {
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
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &fixtures().join("kinopt/smooth_files")).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    finish(
        format!("kinopt {extra}"),
        fit,
        &cfg.weight_time,
        FrontSettings::kinopt(&cfg),
    )
}

pub fn tfopt_case(extra: &str) -> Case {
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &fixtures().join("tfopt/smooth_files")).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    finish(
        format!("tfopt {extra}"),
        fit,
        &cfg.weight_time,
        FrontSettings::tfopt(&cfg),
    )
}

/// The fixture cases of gates A7 and A9: both presets, both `weight_time_vary`, both metrics, TFOpt's default loss 5
/// (L1 prox) and the example's loss 0, KinOpt's default (weighted) and base losses.
pub fn gate_cases() -> Vec<Case> {
    gate_cases_in("")
}

/// `gate_cases` with `mode` (settings lines) before each case's own settings.
pub fn gate_cases_in(mode: &str) -> Vec<Case> {
    vec![
        kinopt_case(mode),
        kinopt_case(&format!("{mode}weight_time_vary = \"alpha_beta\"")),
        kinopt_case(&format!(
            "{mode}loss_type = \"base\"\nweight_time_metric = \"linear\""
        )),
        tfopt_case(mode),
        tfopt_case(&format!("{mode}weight_time_vary = \"alpha_beta\"")),
        tfopt_case(&format!(
            "{mode}loss_type = 0\nprediction_transform = \"none\"\nweight_time_metric = \"linear\""
        )),
    ]
}

pub fn cpu() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .map(|l| l[l.find(':').unwrap() + 2..].to_string())
        })
        .unwrap_or_default()
}

fn write(name: &str, v: &serde_json::Value) {
    let path = format!("{}/../../gates/results/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap() + "\n").unwrap();
}

/// Gates A7 and A9 on the fixtures (one run of each front serves both).
#[test]
fn gates_a7_a9() {
    run_a7_a9("", "");
}

/// A7 and A9 with `weight_time_numerics = "refined"` (R107), their own result files. A7's static solution is then
/// the polished one the front starts from (`refine_static`).
#[test]
fn gates_a7_a9_refined() {
    run_a7_a9("weight_time_numerics = \"refined\"\n", "_refined");
}

/// A7-L1 and A9-L1 (amendment 10), `weight_time_variation = "l1"`, their own result files.
#[test]
fn gates_a7_a9_l1() {
    run_a7_a9("weight_time_variation = \"l1\"\n", "_l1");
}

fn run_a7_a9(mode: &str, suffix: &str) {
    let l1 = mode.contains("\"l1\"");
    let numerics = if mode.contains("refined") {
        "refined"
    } else {
        "standard"
    };
    let variation = if l1 { "l1" } else { "l2" };
    let (mut a7, mut a9) = (Vec::new(), Vec::new());
    let (mut a7_fail, mut a9_fail) = (Vec::new(), Vec::new());
    for mut c in gate_cases_in(mode) {
        let clock = std::time::Instant::now();
        let f = front(&mut c.so, &c.theta, c.kkt, &c.settings, None);
        let front_s = clock.elapsed().as_secs_f64();
        // the front's static point is the polished one in refined mode, and always in L1
        if c.settings.refined || l1 {
            let (xt, _) = ptmweight_core::smooth::shift::refine_static(
                &c.so,
                &c.so.tile(&c.theta),
                &mut c.so.workspace(),
            );
            c.theta = (0..c.theta.len())
                .map(|p| xt[c.so.index_at(p, 0)])
                .collect();
        }
        // A7: the λ = ∞ point is the static solution tiled, bit for bit, with F_α = F_β = 0 and F_fit = F_static
        let p0 = &f.points[0];
        let tiled = c.so.tile(&c.theta);
        let mut ws = c.fit.objective.workspace();
        let f_static = c.fit.objective.value(&c.theta, &mut ws);
        let t = c.so.n_times();
        let mut tile_ok = p0
            .theta
            .iter()
            .zip(&tiled)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        for (p, v) in c.theta.iter().enumerate() {
            for m in 0..t {
                let i = if p >= c.so.objective().layer().n_alpha()
                    && c.so.vary() == ptmweight_core::smooth::objective::Vary::Alpha
                {
                    c.so.index(p, None)
                } else {
                    c.so.index(p, Some(m))
                };
                tile_ok &= p0.theta[i].to_bits() == v.to_bits();
            }
        }
        // A7-L1: every point with λ̂ ≥ 1 is the static solution tiled, bit for bit, with F¹ = 0; at λ̂ = 1 − 1e-3
        // the static point is not the solution
        let mut l1_info = serde_json::Value::Null;
        let mut ok_l1 = true;
        if l1 {
            let sc = c.so.scales().unwrap();
            let two = sc.c_beta > 0.0;
            let at_end: Vec<_> = f
                .points
                .iter()
                .filter(|p| p.lambda_hat_alpha >= 1.0 && (!two || p.lambda_hat_beta >= 1.0))
                .collect();
            let bad = at_end
                .iter()
                .filter(|p| {
                    p.f_alpha != 0.0
                        || p.f_beta != 0.0
                        || p.theta
                            .iter()
                            .zip(&tiled)
                            .any(|(a, b)| a.to_bits() != b.to_bits())
                })
                .count();
            let hat = 1.0 - 1e-3;
            let lam = sc.lambda((hat, hat));
            let mut sw = c.so.workspace();
            let (pg, tol) = c.so.kkt(&tiled, lam, &mut sw);
            let r = c.so.solve(&tiled, lam, &mut sw);
            let moved =
                r.x.iter()
                    .zip(&tiled)
                    .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            let (fa, fb) = c.so.variation(&r.x, (0.0, 0.0), None);
            // the finite λ̂ = 1 point must exist, and the point below must leave the static one
            ok_l1 = at_end.len() >= 2 && bad == 0 && pg > tol && moved > 1e-9 && fa + fb > 0.0;
            l1_info = serde_json::json!({
                "lambda_max": sc.lambda_max, "points_lambda_hat_ge_1": at_end.len(), "of_these_not_static": bad,
                "at_1_minus_1e-3": {"pg_at_static": pg, "tol": tol, "max_abs_theta_move": moved,
                                    "F_alpha": fa, "F_beta": fb},
            });
        }
        let ok7 = ok_l1
            && tile_ok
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
            "l1": l1_info, "pass": ok7,
        }));
        // A9: every finite point passes the KKT test (amendment 9: status kkt or precision); polished points |μ − λ| ≤ 1e-4 λ (μ from the point,
        // its residual bounded, SLSQP confirming; amendment 8)
        let mut rows = Vec::new();
        let mut ok9 = true;
        for p in f.points.iter().skip(1) {
            let sel = &p.starts[p.selected_start.unwrap()];
            let pl = polish(&c.so, p, &c.settings);
            // amendment 10 (L1): pg ≤ max(SPG_PG_TOL, PG_FLOOR), without amendment 9's probe
            let kkt = if l1 {
                p.kkt_passed
            } else {
                p.kkt_status.passed()
            };
            let pass = kkt && pl.as_ref().is_none_or(|q| q.passed);
            ok9 &= pass;
            rows.push(serde_json::json!({
                "source": p.source.as_str(), "lambda_hat_alpha": p.lambda_hat_alpha,
                "lambda_hat_beta": p.lambda_hat_beta, "lambda_alpha": p.lambda_alpha, "lambda_beta": p.lambda_beta,
                "eps_alpha": p.eps_alpha, "eps_beta": p.eps_beta, "F_fit": p.fit, "u": p.u, "v_alpha": p.v_alpha,
                "v_beta": p.v_beta, "pg": sel.pg, "pg_tol": sel.pg_tol, "pg_floor": sel.pg_floor,
                "pg_eff": sel.pg_eff(), "kkt_passed": p.kkt_passed, "kkt_status": p.kkt_status.as_str(),
                "spg_status": sel.status.as_str(), "spg_iterations": sel.iterations,
                "newton_iterations": sel.newton_iterations,
                "starts_passed": p.starts.iter().filter(|s| s.kkt_passed).count(), "starts": p.starts.len(),
                "gap_fill_converged": p.gap_fill.as_ref().map(|g| g.converged),
                "polish_multipliers": pl.as_ref().map(|q| q.multipliers.iter().map(|m| serde_json::json!({
                    "component": m.component, "lambda": m.lambda, "eps": m.eps, "mu": m.mu,
                    "mu_slsqp": m.mu_slsqp, "rel_err": m.rel_err, "passed": m.passed})).collect::<Vec<_>>()),
                "multiplier_residual": pl.as_ref().map(|q| q.residual),
                "multiplier_residual_tol": pl.as_ref().map(|q| q.residual_tol),
                "slsqp_fit_drop": pl.as_ref().map(|q| q.fit_drop), "slsqp_fit_drop_tol": pl.as_ref().map(|q| q.fit_drop_tol),
                "slsqp_theta_move": pl.as_ref().map(|q| q.theta_move),
                "slsqp_theta_move_tol": pl.as_ref().map(|q| q.theta_move_tol),
                "slsqp_confirmed": pl.as_ref().map(|q| q.confirmed),
                "polish_converged": pl.as_ref().map(|q| q.converged), "polish_passed": pl.as_ref().map(|q| q.passed),
                "pass": pass,
            }));
        }
        if !ok9 {
            a9_fail.push(c.name.clone());
        }
        a9.push(serde_json::json!({
            "case": c.name, "n_vars": c.so.n_vars(), "F_static": f.f_static, "front_wall_s_info": front_s,
            "C_fit": f.scales.c_fit, "C_alpha": f.scales.c_alpha, "C_beta": f.scales.c_beta, "S": f.scales.s,
            "power_steps": f.scales.power_steps, "n_points": f.points.len(),
            "reached_max_points": f.reached_max_points, "unresolved_pairs": f.unresolved,
            "dominated_before_resolve": f.dominated_before, "resolved_points": f.resolved, "still_dominated": f.dominated,
            "points_u_negative": f.points.iter().filter(|p| p.u < 0.0).count(),
            "fills": f.points.iter().filter(|p| p.gap_fill.is_some()).count(), "pairs_over_tol_after_resolve": f.over_tol,
            "points_with_newton": f.points.iter().filter(|p| p.selected().is_some_and(|s| s.newton_iterations > 0)).count(),
            "warnings": f.warnings.iter().map(|w| w.message.clone()).collect::<Vec<_>>(),
            "points": rows, "pass": ok9,
        }));
    }
    let hw = cpu();
    write(
        &format!("a7_smooth{suffix}.json"),
        &serde_json::json!({
            "gate": "A7", "numerics": numerics, "variation": variation, "status": if a7_fail.is_empty() { "pass" } else { "fail" }, "cpu": hw,
            "rule": if l1 {
                "amendment 10, A7-L1: the lambda = inf point and every point with lambda_hat >= 1 equal the static \
                 solution (polished, refine_static) tiled over t bit for bit, F_alpha = F_beta = 0; at lambda_hat = \
                 1 - 1e-3 the solution is not static"
            } else {
                "the lambda = inf point equals the static solution tiled over t bit for bit; F_alpha = F_beta = 0"
            },
            "cases": a7, "failures": a7_fail,
        }),
    );
    write(
        &format!("a9_smooth_kkt{suffix}.json"),
        &serde_json::json!({
            "gate": "A9", "numerics": numerics, "variation": variation, "status": if a9_fail.is_empty() { "pass" } else { "fail" }, "cpu": hw,
            "rule": if l1 {
                "amendment 10, A9-L1: every finite front point: ||prox(theta - grad F) - theta||_inf <= \
                 max(SPG_PG_TOL, PG_FLOOR), SPG_PG_TOL = 1e-9 max(S, ||grad Phi||_inf), PG_FLOOR = 0 (F^1 has no \
                 Hessian); no multiplier or SLSQP part"
            } else {
                "every finite front point: ||P(theta - grad Phi) - theta||_inf <= max(SPG_PG_TOL, PG_FLOOR), \
                     SPG_PG_TOL = 1e-9 max(S, ||grad Phi||_inf), PG_FLOOR = eps_mach ||theta||_inf (lambda_alpha \
                     ||H_alpha||_inf + lambda_beta ||H_beta||_inf) (amendments 5, 6); polished points: each \
                     |mu - lambda| <= 1e-4 lambda, mu the inf-norm (Chebyshev) multipliers (R90) at the point with residual <= \
                     max(SPG_PG_TOL, PG_FLOOR), and the SLSQP polish neither lowering F_fit beyond its accuracy nor \
                     moving theta by more than 1e-6 max(1, ||theta||_inf) (amendment 8; mu_slsqp reported beside)"
            },
            "cases": a9, "failures": a9_fail,
        }),
    );
    assert!(a7_fail.is_empty(), "A7 fails: {a7_fail:?}");
    assert!(a9_fail.is_empty(), "A9 fails: {a9_fail:?}");
}

/// Every bit of a front (points, starts, fills): λ̂, λ, ε, F, u, v, Θ, Φ and pg of every start.
fn front_bits(f: &ptmweight_core::smooth::front::Front) -> Vec<u64> {
    let mut out = vec![f.points.len() as u64];
    for p in &f.points {
        for v in [
            p.lambda_hat_alpha,
            p.lambda_hat_beta,
            p.lambda_alpha,
            p.lambda_beta,
            p.eps_alpha,
            p.eps_beta,
            p.fit,
            p.u,
            p.v_alpha,
            p.v_beta,
        ] {
            out.push(v.to_bits());
        }
        out.extend(p.theta.iter().map(|v| v.to_bits()));
        for s in &p.starts {
            out.extend(s.theta.iter().map(|v| v.to_bits()));
            out.extend([s.value.phi.to_bits(), s.pg.to_bits(), s.iterations as u64]);
        }
    }
    out
}

/// A5 for the smooth mode: the adaptive fronts (S2), 1-D and 2-D, are bit-identical for 1, 2 and 7 threads (the
/// insertion order is fixed by the front, the parallel solves of a pass depend only on the front before it).
#[test]
fn fronts_do_not_depend_on_the_thread_count() {
    for mk in [
        || kinopt_case(""),
        || kinopt_case("weight_time_vary = \"alpha_beta\"\nweight_time_max_points = 40"),
        || tfopt_case(""),
        || tfopt_case("weight_time_vary = \"alpha_beta\"\nweight_time_max_points = 40"),
    ] {
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut c = mk();
                let f = front(&mut c.so, &c.theta, c.kkt, &c.settings, None);
                (c.name, front_bits(&f))
            })
        };
        let (name, want) = run(1);
        for threads in [2, 7] {
            assert!(
                run(threads).1 == want,
                "{name}: {threads} threads differ from 1"
            );
        }
        eprintln!(
            "{name}: {} words bit-identical for 1, 2, 7 threads",
            want.len()
        );
    }
}

/// R65: the free point (λ̂ = λ̂_min) of TFOpt's loss-0 fixture, where SPG reaches its iteration limit, passes A9 with
/// the projected Newton refinement (measured before at b78de67: pg 4.0 × its tolerance, iteration limit).
#[test]
fn newton_finishes_the_point_spg_cannot() {
    let mut c = tfopt_case(
        "loss_type = 0\nprediction_transform = \"none\"\nweight_time_metric = \"linear\"",
    );
    c.settings.max_points = 3;
    let f = front(&mut c.so, &c.theta, c.kkt, &c.settings, None);
    let p = f.points.last().unwrap();
    assert_eq!(p.lambda_hat_alpha, c.settings.lambda_range[0]);
    let sel = p.selected().unwrap();
    let pl = polish(&c.so, p, &c.settings);
    eprintln!(
        "λ̂ {:e}: starts with Newton {}/{}, selected: SPG {} it, Newton {} it, {}, pg {:.3e} <= {:.3e}; polish {:?}",
        p.lambda_hat_alpha,
        p.starts.iter().filter(|s| s.newton_iterations > 0).count(),
        p.starts.len(),
        sel.iterations,
        sel.newton_iterations,
        sel.status.as_str(),
        sel.pg,
        sel.pg_eff(),
        pl.as_ref().map(|q| q.multipliers.iter().map(|m| m.rel_err).collect::<Vec<_>>())
    );
    assert!(
        p.starts.iter().any(|s| s.newton_iterations > 0),
        "SPG reached the stop alone"
    );
    assert!(p.kkt_passed && pl.is_none_or(|q| q.passed));
}

fn start(id: usize, phi: f64, kkt: bool) -> SmoothStart {
    SmoothStart {
        start_id: id,
        theta: vec![],
        value: ptmweight_core::smooth::objective::SmoothValue {
            phi,
            fit: phi,
            f_alpha: 0.0,
            f_beta: 0.0,
        },
        pg: 0.0,
        pg_tol: 0.0,
        pg_floor: 0.0,
        iterations: 0,
        evaluations: 0,
        newton_iterations: 0,
        status: ptmweight_core::smooth::spg::SpgStatus::Converged,
        kkt_passed: kkt,
        kkt_status: if kkt {
            ptmweight_core::smooth::front::KktStatus::Kkt
        } else {
            ptmweight_core::smooth::front::KktStatus::Fail
        },
    }
}

/// Ruling R85: starts whose Φ lie within `SELECT_REL`·|Φ| of the lowest are the same minimum reached to the solver's
/// accuracy; the lowest start id among them is selected, the same at any scale of Φ (A14).
#[test]
fn starts_at_the_same_minimum_select_the_lowest_id_at_any_scale() {
    for scale in [1.0, 100.0, 1e-3, 3.0] {
        let s = |phis: &[(f64, bool)]| {
            let v: Vec<SmoothStart> = phis
                .iter()
                .enumerate()
                .map(|(i, &(p, k))| start(i, p * scale, k))
                .collect();
            select(&v)
        };
        // 1e-11 apart: one minimum, the first start
        assert_eq!(
            s(&[(1.0 + 1e-11, true), (1.0, true), (1.0 + 5e-9, true)]),
            0
        );
        // 1e-6 apart: two minima, the lower
        assert_eq!(s(&[(1.0 + 1e-6, true), (1.0, true)]), 1);
        // a start that failed the KKT test is not selected while one passed
        assert_eq!(s(&[(0.5, false), (1.0, true)]), 1);
        assert_eq!(s(&[(1.0 + 1e-12, false), (1.0, false)]), 0);
    }
}

/// Ruling R87 (spec §6, orthant projection at the L1 kink): at points of the TFOpt fixture's 2-D front (loss 5, L1 on
/// β) where the plain two-metric direction was not a descent direction (a failed line search, branch smooth-2d-front
/// 10a90a5), the refinement with the orthant projection converges to the A9 test.
#[test]
fn newton_with_the_orthant_projection_converges_at_the_kink() {
    let mut c = tfopt_case("weight_time_vary = \"alpha_beta\"");
    let text = std::fs::read_to_string(fixtures().join("tfopt/smooth_newton_kink.json")).unwrap();
    let d: serde_json::Value = serde_json::from_str(&text).unwrap();
    let v: Vec<f64> = d["scales"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    c.so.set_scales(ptmweight_core::smooth::scale::Scales {
        c_fit: v[0],
        c_alpha: v[1],
        c_beta: v[2],
        s: v[3],
        hess_inf_alpha: v[4],
        hess_inf_beta: v[5],
        directions: v[6] as usize,
        power_steps: v[7] as usize,
        lambda_max: None,
    });
    for p in d["points"].as_array().unwrap() {
        let x: Vec<f64> = p["theta"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let lam = (p["la"].as_f64().unwrap(), p["lb"].as_f64().unwrap());
        let mut sw = c.so.workspace();
        let r = ptmweight_core::smooth::newton::refine(&c.so, &x, lam, None, &mut sw);
        let floor = c.so.pg_floor(&r.x, lam);
        eprintln!(
            "lambda_hat ({}, {}): {:?} after {} iterations, pg {:e} (tol {:e}, floor {:e})",
            p["lha"], p["lhb"], r.status, r.iterations, r.pg, r.tol, floor
        );
        assert!(
            r.pg <= r.tol.max(floor),
            "lambda_hat ({}, {}): {:?}, pg {:e} > max({:e}, {:e})",
            p["lha"],
            p["lhb"],
            r.status,
            r.pg,
            r.tol,
            floor
        );
    }
}

/// R90: A9's multipliers minimise the ∞-norm of the residual (a Chebyshev fit). A constant fit to (0, 0, 0, 4): least
/// squares (μ = −1) leaves 3, the Chebyshev fit (μ = −2) leaves 2, under a bound of 2.5.
#[test]
fn chebyshev_multipliers_meet_an_inf_bound_least_squares_misses() {
    use ptmweight_core::smooth::front::chebyshev;
    let a = [0.0, 0.0, 0.0, 4.0];
    let b = vec![vec![1.0; 4]];
    let ls_mu = -a.iter().sum::<f64>() / 4.0;
    let ls_res = a.iter().fold(0.0f64, |m, v| m.max((v + ls_mu).abs()));
    let (mu, res) = chebyshev(&a, &b);
    assert!(
        ls_res > 2.5 && res <= 2.5,
        "ls {ls_res}, chebyshev {res} at {mu:?}"
    );
    assert!((mu[0] + 2.0).abs() < 1e-12 && (res - 2.0).abs() < 1e-12);
    // two unknowns: the minimax line through (0, 0), (1, 1), (2, 0) is y = 1/2 (error 1/2; least squares: 2/3)
    let a = [0.0, 1.0, 0.0];
    let b = vec![vec![-1.0; 3], vec![0.0, -1.0, -2.0]];
    let (mu, res) = chebyshev(&a, &b);
    assert!((res - 0.5).abs() < 1e-12, "{res} at {mu:?}");
    assert!((mu[0] - 0.5).abs() < 1e-12 && mu[1].abs() < 1e-12, "{mu:?}");
    // a column of zeros: its multiplier is not determined; the residual is still the least possible
    let (mu, res) = chebyshev(&[1.0, -3.0], &[vec![0.0, 0.0], vec![1.0, 1.0]]);
    assert!(
        (res - 2.0).abs() < 1e-12 && (mu[1] - 1.0).abs() < 1e-12,
        "{res} at {mu:?}"
    );
}

/// R90, R91: at points of the TFOpt fixture's 2-D front where A9's least-squares multipliers failed the residual
/// bound (branch smooth-2d-front 9614503: just over it, or 118–618 times it with L1 entries at the kink to rounding
/// counted free), the Chebyshev multipliers on the free set of R91's kink test meet max(SPG_PG_TOL, PG_FLOOR) and
/// |μ − λ| ≤ 1e-4·λ.
#[test]
fn point_multipliers_meet_the_bound_at_the_kink_and_in_the_inf_norm() {
    use ptmweight_core::smooth::front::{point_multipliers, POLISH_MU_REL};
    use ptmweight_core::smooth::newton::at_kink;
    // R91's test: 0 to rounding, relative to max(1, ‖θ‖∞)
    assert!(at_kink(1.1e-16, 0.5) && at_kink(-2.2e-16, 1.0) && !at_kink(2.3e-16, 1.0));
    assert!(at_kink(2e-15, 10.0) && !at_kink(3e-15, 10.0));
    let mut c = tfopt_case("weight_time_vary = \"alpha_beta\"");
    let text = std::fs::read_to_string(fixtures().join("tfopt/smooth_multipliers.json")).unwrap();
    let d: serde_json::Value = serde_json::from_str(&text).unwrap();
    let v: Vec<f64> = d["scales"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    c.so.set_scales(ptmweight_core::smooth::scale::Scales {
        c_fit: v[0],
        c_alpha: v[1],
        c_beta: v[2],
        s: v[3],
        hess_inf_alpha: v[4],
        hess_inf_beta: v[5],
        directions: v[6] as usize,
        power_steps: v[7] as usize,
        lambda_max: None,
    });
    let mut bad = Vec::new();
    for p in d["points"].as_array().unwrap() {
        let x: Vec<f64> = p["theta"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let lam = (p["la"].as_f64().unwrap(), p["lb"].as_f64().unwrap());
        let live = c.so.live(&x);
        let comps: Vec<usize> = (0..live.len()).filter(|&k| live[k]).collect();
        let (mu, res) = point_multipliers(&c.so, &x, lam, &comps);
        let mut sw = c.so.workspace();
        let tol = c.so.kkt(&x, lam, &mut sw).1.max(c.so.pg_floor(&x, lam));
        let lc = [lam.0, lam.1];
        let rel: Vec<f64> = comps
            .iter()
            .zip(&mu)
            .map(|(&k, m)| (m - lc[k]).abs() / lc[k])
            .collect();
        eprintln!(
            "{} ({}, {}): residual {:e} / bound {:e} = {:.3}, rel_err {:?}",
            p["kind"],
            p["lha"],
            p["lhb"],
            res,
            tol,
            res / tol,
            rel
        );
        if res > tol || rel.iter().any(|&r| r > POLISH_MU_REL) {
            bad.push(format!("{} ({}, {})", p["kind"], p["lha"], p["lhb"]));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Amendment 9's probe accepts a converged point and rejects the same point moved off it: at a front point (status
/// `kkt`), and at that point moved halfway to the static solution (no longer stationary), the status is `fail`.
#[test]
fn the_precision_probe_accepts_a_minimum_and_rejects_a_moved_point() {
    let mut c = tfopt_case("");
    c.settings.max_points = 3;
    let f = front(&mut c.so, &c.theta, c.kkt, &c.settings, None);
    let p = f.points.last().unwrap();
    assert_eq!(p.kkt_status, ptmweight_core::smooth::front::KktStatus::Kkt);
    let lam = (p.lambda_alpha, p.lambda_beta);
    let mut sw = c.so.workspace();
    assert!(
        c.so.probe(&p.theta, lam, &mut sw),
        "no descent at a minimum"
    );
    let stat = &f.points[0].theta;
    let moved: Vec<f64> = p
        .theta
        .iter()
        .zip(stat)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let (pg, tol) = c.so.kkt(&moved, lam, &mut sw);
    let floor = c.so.pg_floor(&moved, lam);
    assert!(
        !c.so.probe(&moved, lam, &mut sw),
        "the probe finds the descent"
    );
    assert_eq!(
        c.so.kkt_status(&moved, lam, pg, tol, floor, &mut sw),
        ptmweight_core::smooth::front::KktStatus::Fail
    );
}

// ---- issue #1 diagnostic (after fix 3, before fix 1): is the A9 residual near its bound cancellation in F_α?

/// a + b exactly as (sum, error) (Knuth).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// a·b exactly as (product, error) (Dekker, no FMA).
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let split = |x: f64| {
        let c = 134217729.0 * x;
        let h = c - (c - x);
        (h, x - h)
    };
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

type Dd = (f64, f64);
fn dd_add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    let (s, e2) = two_sum(s, e + a.1 + b.1);
    (s, e2)
}
fn dd_mul_d(a: Dd, b: f64) -> Dd {
    let (p, e) = two_prod(a.0, b);
    two_sum(p, e + a.1 * b)
}
fn dd_div_d(a: Dd, b: f64) -> Dd {
    let q = a.0 / b;
    let (p, e) = two_prod(q, b);
    let r = ((a.0 - p) - e + a.1) / b;
    two_sum(q, r)
}

/// ∇(λ_α F_α + λ_β F_β) at x in double-double, rounded once per entry; and the count of the differences x(t+1) − x(t)
/// that are inexact in double (an exact difference leaves nothing for double-double to recover).
fn variation_grad_dd(so: &SmoothObjective, x: &[f64], lam: (f64, f64)) -> (Vec<f64>, usize, usize) {
    let t = so.n_times();
    let n_alpha = so.objective().layer().n_alpha();
    let dtau = so.dtau();
    let mut g: Vec<Dd> = vec![(0.0, 0.0); x.len()];
    let (mut inexact, mut diffs) = (0, 0);
    let rows: Vec<usize> = (0..x.len() / t).filter(|&p| !so.is_shared(p * t)).collect();
    for (row, &p) in rows.iter().enumerate() {
        let l = if row < n_alpha { lam.0 } else { lam.1 };
        if l == 0.0 {
            continue;
        }
        let r = p * t;
        for m in 0..t - 1 {
            let d = two_sum(x[r + m + 1], -x[r + m]);
            diffs += 1;
            inexact += (d.1 != 0.0) as usize;
            let v = dd_div_d(d, dtau[m]);
            let term = dd_mul_d(dd_div_d(v, dtau[m]), 2.0 * l);
            g[r + m + 1] = dd_add(g[r + m + 1], term);
            g[r + m] = dd_add(g[r + m], (-term.0, -term.1));
        }
    }
    (g.iter().map(|v| v.0 + v.1).collect(), inexact, diffs)
}

/// Issue #1's diagnostic: at the front points nearest their A9 bound (pg / max(tol, floor)), recompute ∇F_α, ∇F_β
/// in double-double and the pg test with them, nothing else changed. Writes gates/results/issue1_diagnostic.json.
#[test]
fn issue1_diagnostic_cancellation() {
    use ptmweight_core::smooth::spg::pg_test;
    let mut out = Vec::new();
    for mut c in gate_cases() {
        let f = front(&mut c.so, &c.theta, c.kkt, &c.settings, None);
        let mut pts: Vec<_> = f.points.iter().skip(1).collect();
        let ratio = |p: &&ptmweight_core::smooth::front::FrontPoint| {
            let s = p.selected().unwrap();
            s.pg / s.pg_eff()
        };
        pts.sort_by(|a, b| ratio(b).total_cmp(&ratio(a)));
        let mut sw = c.so.workspace();
        for p in pts.iter().take(5) {
            let lam = (p.lambda_alpha, p.lambda_beta);
            let x = &p.theta;
            let n = x.len();
            let mut g = vec![0.0; n];
            c.so.eval(x, lam, Some(&mut g), &mut sw);
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            let (pg, tol) = pg_test(c.so.domain(), x, &g, &mut a, &mut b, &mut sw);
            // the same with the variation part in double-double
            let mut gf = vec![0.0; n];
            c.so.eval(x, (0.0, 0.0), Some(&mut gf), &mut sw);
            let (gv, inexact, diffs) = variation_grad_dd(&c.so, x, lam);
            let gdd: Vec<f64> = gf.iter().zip(&gv).map(|(a, b)| a + b).collect();
            let (pg_dd, _) = pg_test(c.so.domain(), x, &gdd, &mut a, &mut b, &mut sw);
            let floor = c.so.pg_floor(x, lam);
            out.push(serde_json::json!({
                "case": c.name, "lambda_hat_alpha": p.lambda_hat_alpha, "lambda_hat_beta": p.lambda_hat_beta,
                "source": p.source.as_str(), "pg": pg, "pg_double_double": pg_dd, "tol": tol, "floor": floor,
                "ratio": pg / tol.max(floor), "kkt_status": p.kkt_status.as_str(),
                "inexact_differences": inexact, "differences": diffs,
            }));
        }
    }
    write(
        "issue1_diagnostic.json",
        &serde_json::json!({"diagnostic": "issue #1, after fix 3", "cpu": cpu(), "points": out,
            "command": "cargo test -p ptmweight-core --release --test smooth issue1_diagnostic_cancellation"}),
    );
}
