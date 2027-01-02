//! Gate A14 (ACCEPTANCE, amendments 6, 7 and 8): the smooth front is scale-free. On the smooth fixtures of both
//! presets, defaults and `vary = "alpha_beta"`: (i) minutes → hours, (ii) the time design ×3, (iii) the observed data
//! ×10 (TFOpt loss 0 and KinOpt base, `prediction_transform = "none"`) give the same front: the same number of
//! points, every point's λ̂ within 1e-6 absolute, u and v within the point's solver-determined tolerance (amendment 8:
//! max(1e-6, tol(run 1) + tol(run 2)), `tolerances`) at every point that passes A9 (the KKT test and, where
//! polished, the multiplier check) in both runs, and the selected point's α(t) and β(t) within 1e-6 absolute; (iv) a
//! layer with no time-varying direction gives the static point alone with its Warning. Writes
//! gates/results/a14_scale_free.json.
//!
//! The selected point is the run path's (`smooth::select::select` with the config's `weight_time_select`, default
//! cv); its Θ is α(t), β(t) in the smooth layout, compared elementwise. Points failing A9 in either run are reported
//! with their differences, not compared.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{
    front, polish, Front, FrontPoint, FrontSettings, Source, SELECT_REL,
};
use ptmweight_core::smooth::newton::{free_set, sensitivity};
use ptmweight_core::smooth::objective::{SmoothObjective, Variation, Vary};
use ptmweight_core::smooth::select::{select, SelectRule};
use ptmweight_core::smooth::shift::solve_phi;
use ptmweight_core::solve::solve_static;

const TOL: f64 = 1e-6;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// How a variant rewrites the time columns and the values of the input tables.
#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    /// Time labels: t ↦ t·time_factor, in `time_unit`.
    time_factor: f64,
    time_unit: &'static str,
    value_factor: f64,
}

const BASE: Variant = Variant {
    name: "base",
    time_factor: 1.0,
    time_unit: "min",
    value_factor: 1.0,
};
const VARIANTS: [Variant; 3] = [
    Variant {
        name: "minutes to hours",
        time_factor: 1.0 / 60.0,
        time_unit: "h",
        value_factor: 1.0,
    },
    Variant {
        name: "time design x3",
        time_factor: 3.0,
        time_unit: "min",
        value_factor: 1.0,
    },
    Variant {
        name: "data x10",
        time_factor: 1.0,
        time_unit: "min",
        value_factor: 10.0,
    },
];

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &p);
        } else {
            std::fs::copy(e.path(), p).unwrap();
        }
    }
}

/// A CSV with `lead` identifier columns: time labels ×tf, values ×vf.
fn rewrite_csv(path: &Path, lead: usize, v: Variant) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = String::new();
    for (r, line) in text.lines().enumerate() {
        let cells: Vec<String> = line
            .split(',')
            .enumerate()
            .map(|(c, x)| {
                if c < lead || x.is_empty() {
                    x.to_string()
                } else if r == 0 {
                    format!("{}", x.parse::<f64>().unwrap() * v.time_factor)
                } else {
                    format!("{}", x.parse::<f64>().unwrap() * v.value_factor)
                }
            })
            .collect();
        out += &cells.join(",");
        out += "\n";
    }
    std::fs::write(path, out).unwrap();
}

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-a14-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// A front and each point's A9 verdict (the KKT test and, where polished, the multiplier check; λ = ∞: the static
/// KKT verdict).
struct Run {
    front: Front,
    a9: Vec<bool>,
    /// Per point: the amendment 8 tolerances [u, v_α, v_β] and whether its curvature is certified.
    tol: Vec<([f64; 3], bool)>,
    /// The selected point (the run path's selection): its index, its Θ, the rule used, and the CV refits of that
    /// point that did not pass their KKT test.
    selected: usize,
    selected_theta: Vec<f64>,
    select_rule: &'static str,
    selected_refits_not_kkt: usize,
}

/// Amendment 8 (R88): a point's own first-order tolerances on u, v_α, v_β. ρ = max(SPG_PG_TOL·max(S, ‖∇Φ‖∞),
/// PG_FLOOR); w_c = H⁻¹P_N∇F_c on the refinement's free set (`sensitivity`); δ_c = ρ‖w_c‖₁ per live component,
/// δ_fit = ρΣ_c λ_c‖w_c‖₁; tol_u = δ_fit/(F_static − F_free), tol_v_c = δ_c/F_c,free (1-D: the one component's δ for
/// v_α and v_β). Not certified (CG meets pᵀHp ≤ 0 or does not reach PN_CG_TOL): no allowance, [0; 3]. λ = ∞: [0; 3].
fn tolerances(so: &SmoothObjective, f: &Front, p: &FrontPoint) -> ([f64; 3], bool) {
    let lam = (p.lambda_alpha, p.lambda_beta);
    if !lam.0.is_finite() {
        return ([0.0; 3], true);
    }
    // L1 (amendment 10): the curvature is not certified (F¹ has no Hessian), tolerance 1e-6
    if so.variation_kind() == Variation::L1 {
        return ([0.0; 3], false);
    }
    let mut sw = so.workspace();
    let (free, _) = free_set(so, &p.theta, lam, &mut sw);
    let rho = so
        .kkt(&p.theta, lam, &mut sw)
        .1
        .max(so.pg_floor(&p.theta, lam));
    let live = so.live(&p.theta);
    let lam_c = p.lam_comp(so);
    let n = p.theta.len();
    let mut delta = vec![0.0; so.n_comp()];
    for c in 0..so.n_comp() {
        if !live[c] {
            continue;
        }
        let wt = match (so.vary(), c) {
            (Vary::Alpha, _) => (1.0, 1.0),
            (_, 0) => (1.0, 0.0),
            _ => (0.0, 1.0),
        };
        let mut g = vec![0.0; n];
        so.variation(&p.theta, wt, Some(&mut g));
        match sensitivity(so, &p.theta, lam, &free, &g, &mut sw) {
            Some(w) => delta[c] = rho * w.iter().map(|v| v.abs()).sum::<f64>(),
            None => return ([0.0; 3], false),
        }
    }
    let d_fit: f64 = delta.iter().zip(&lam_c).map(|(d, l)| d * l).sum();
    let r = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let (d_a, d_b) = if delta.len() == 1 {
        (delta[0], delta[0])
    } else {
        (delta[0], delta[1])
    };
    (
        [
            r(d_fit, f.f_static - f.free.0),
            r(d_a, f.free.1),
            r(d_b, f.free.2),
        ],
        true,
    )
}

fn smooth(fit: StaticFit, wt: &ptmweight_core::config::WeightTimeConfig, s: FrontSettings) -> Run {
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt).unwrap();
    let front = front(&mut so, &best.x, best.kkt.passed, &s, None);
    let a9 = front
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.kkt_status.passed() && (i == 0 || polish(&so, p, &s).is_none_or(|q| q.passed))
        })
        .collect();
    let tol = front
        .points
        .iter()
        .map(|p| tolerances(&so, &front, p))
        .collect();
    let sel = select(
        &so,
        &front,
        SelectRule::parse(&wt.select),
        &fit.geometry,
        &fit.rule,
        &sol,
    );
    Run {
        selected_theta: front.points[sel.index].theta.clone(),
        selected: sel.index,
        select_rule: sel.rule.as_str(),
        selected_refits_not_kkt: sel.cv.get(sel.index).map_or(0, |c| c.refits_not_kkt),
        front,
        a9,
        tol,
    }
}

fn kinopt_front(extra: &str, v: Variant, tag: &str) -> Run {
    let dir = temp(&format!("kin-{tag}"));
    copy_dir(&fixtures().join("kinopt/smooth_files"), &dir);
    rewrite_csv(&dir.join("input1.csv"), 1, v);
    let text = format!(
        "time_unit = \"{}\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}",
        v.time_unit
    );
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &dir).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    let f = smooth(fit, &cfg.weight_time, FrontSettings::kinopt(&cfg));
    std::fs::remove_dir_all(&dir).unwrap();
    f
}

/// The TFOpt fit of a variant (the fixture rewritten), its config, and the folder to remove.
fn tfopt_variant(extra: &str, v: Variant, tag: &str) -> (StaticFit, TfoptConfig) {
    let dir = temp(&format!("tfv-{tag}"));
    copy_dir(&fixtures().join("tfopt/smooth_files"), &dir);
    rewrite_csv(&dir.join("input1.csv"), 3, v);
    rewrite_csv(&dir.join("input3.csv"), 2, v);
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"{}\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}",
        v.time_unit
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &dir).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    (fit, cfg)
}

/// R107: SLSQP's static solutions of the TFOpt variants differ by up to ~5e-6 (data ×10: its stop is on F, which
/// resolves θ only to about √ε); `refine_static` (weight_time_numerics = "refined") brings each to within 1e-10 of
/// the base run's. Fails if `refine_static` returns its start unchanged.
#[test]
fn the_refined_static_solutions_of_the_tfopt_variants_agree() {
    let polish = |f: &StaticFit, cfg: &TfoptConfig, x: &[f64]| {
        let so = SmoothObjective::new(f.objective.clone(), &f.geometry, &cfg.weight_time).unwrap();
        let (xt, _) =
            ptmweight_core::smooth::shift::refine_static(&so, &so.tile(x), &mut so.workspace());
        (0..x.len())
            .map(|p| xt[so.index_at(p, 0)])
            .collect::<Vec<f64>>()
    };
    let max_diff = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    };
    let mut worst_slsqp = 0.0f64;
    for extra in ["", "loss_type = 0\nprediction_transform = \"none\""] {
        let (fb, cb) = tfopt_variant(extra, BASE, "sb");
        let xb = solve_static(&fb.objective, &fb.geometry, fb.starts.clone(), &fb.rule)
            .selected()
            .x
            .clone();
        let pb = polish(&fb, &cb, &xb);
        for v in VARIANTS {
            let (fv, cv) = tfopt_variant(extra, v, "sv");
            let xv = solve_static(&fv.objective, &fv.geometry, fv.starts.clone(), &fv.rule)
                .selected()
                .x
                .clone();
            let (d_slsqp, d_refined) = (max_diff(&xb, &xv), max_diff(&pb, &polish(&fv, &cv, &xv)));
            eprintln!(
                "[{}] {}: max |dtheta_static| SLSQP {d_slsqp:.3e}, refined {d_refined:.3e}",
                extra.replace('\n', " "),
                v.name
            );
            worst_slsqp = worst_slsqp.max(d_slsqp);
            assert!(
                d_refined <= 1e-10,
                "{} [{extra}]: refined static solutions differ by {d_refined:e}",
                v.name
            );
        }
    }
    assert!(
        worst_slsqp > 1e-7,
        "the fixture no longer shows SLSQP's spread ({worst_slsqp:e})"
    );
}

fn tfopt_front(extra: &str, v: Variant, tag: &str) -> Run {
    let dir = temp(&format!("tf-{tag}"));
    copy_dir(&fixtures().join("tfopt/smooth_files"), &dir);
    rewrite_csv(&dir.join("input1.csv"), 3, v);
    rewrite_csv(&dir.join("input3.csv"), 2, v);
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"{}\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}",
        v.time_unit
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &dir).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    let f = smooth(fit, &cfg.weight_time, FrontSettings::tfopt(&cfg));
    std::fs::remove_dir_all(&dir).unwrap();
    f
}

/// |a − b|, 0 where both are the same infinity.
fn diff(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else {
        (a - b).abs()
    }
}

/// The comparison of two fronts (amendment 7): the same count; max |Δλ̂| over every point; max |Δu|, |Δv| over the
/// points passing A9 in both runs; the points failing A9 in either run, with their differences (reported, not
/// compared); α(t), β(t) at each run's selected point within 1e-6 absolute, elementwise.
fn compare(a: &Run, b: &Run) -> serde_json::Value {
    let (fa, fb) = (&a.front, &b.front);
    let same = fa.points.len() == fb.points.len();
    let (mut dl, mut du, mut dv) = (0.0f64, 0.0f64, 0.0f64);
    let (mut compared, mut over, mut not_a9) = (0usize, Vec::new(), Vec::new());
    let (mut over_uv, mut uncertified) = (0usize, 0usize);
    if same {
        for (k, (p, q)) in fa.points.iter().zip(&fb.points).enumerate() {
            let pl = diff(p.lambda_hat_alpha, q.lambda_hat_alpha)
                .max(diff(p.lambda_hat_beta, q.lambda_hat_beta));
            let pu = diff(p.u, q.u);
            let pva = diff(p.v_alpha, q.v_alpha);
            let pvb = diff(p.v_beta, q.v_beta);
            let pv = pva.max(pvb);
            // amendment 8: max(1e-6, tol(run 1) + tol(run 2))
            let (ta, tb) = (a.tol[k], b.tol[k]);
            let t: Vec<f64> = (0..3).map(|j| TOL.max(ta.0[j] + tb.0[j])).collect();
            let within_uv = pu <= t[0] && pva <= t[1] && pvb <= t[2];
            let pt = p
                .theta
                .iter()
                .zip(&q.theta)
                .fold(0.0f64, |m, (x, y)| m.max(diff(*x, *y)));
            dl = dl.max(pl);
            let row = serde_json::json!({
                "lambda_hat": [p.lambda_hat_alpha, p.lambda_hat_beta], "source": p.source.as_str(),
                "d_lambda_hat": pl, "d_u": pu, "d_v_alpha": pva, "d_v_beta": pvb, "d_theta_info": pt,
                "tol_u_v": t, "tol_runs": [ta.0, tb.0], "curvature_certified": [ta.1, tb.1],
                "a9_passed": [a.a9[k], b.a9[k]],
            });
            if !(ta.1 && tb.1) {
                uncertified += 1;
            }
            if a.a9[k] && b.a9[k] {
                compared += 1;
                (du, dv) = (du.max(pu), dv.max(pv));
                if pl > TOL || !within_uv {
                    over_uv += usize::from(!within_uv);
                    over.push(row);
                }
            } else {
                not_a9.push(row);
            }
        }
    }
    let d_sel = if a.selected_theta.len() == b.selected_theta.len() {
        a.selected_theta
            .iter()
            .zip(&b.selected_theta)
            .fold(0.0f64, |m, (x, y)| m.max(diff(*x, *y)))
    } else {
        f64::INFINITY
    };
    let sel_pass = d_sel <= TOL;
    let pass = same && dl <= TOL && over_uv == 0 && sel_pass;
    serde_json::json!({
        "points": [fa.points.len(), fb.points.len()], "same_number_of_points": same,
        "max_abs_lambda_hat": dl, "points_compared_u_v": compared, "max_abs_u": du, "max_abs_v": dv,
        "points_over_tol": over.len(), "points_over_tol_u_v": over_uv,
        "points_curvature_not_certified": uncertified, "over_tol": over,
        "points_failing_a9_reported": not_a9.len(), "failing_a9": not_a9,
        "selected_point": {
            "rule": [a.select_rule, b.select_rule], "index": [a.selected, b.selected],
            "lambda_hat": [[fa.points[a.selected].lambda_hat_alpha, fa.points[a.selected].lambda_hat_beta],
                           [fb.points[b.selected].lambda_hat_alpha, fb.points[b.selected].lambda_hat_beta]],
            "cv_refits_not_kkt": [a.selected_refits_not_kkt, b.selected_refits_not_kkt],
            "max_abs_alpha_beta": if d_sel.is_finite() { serde_json::json!(d_sel) } else { serde_json::json!("different lengths") },
            "pass": sel_pass,
        },
        "pass": pass,
    })
}

#[test]
fn gate_a14() {
    run_a14("", "a14_scale_free.json");
}

/// A14 with `weight_time_numerics = "refined"` (R107), its own result file; the default gate is `gate_a14`.
#[test]
fn gate_a14_refined() {
    run_a14(
        "weight_time_numerics = \"refined\"\n",
        "a14_scale_free_refined.json",
    );
}

/// A14-L1 (amendment 10), its own result file.
#[test]
fn gate_a14_l1() {
    run_a14("weight_time_variation = \"l1\"\n", "a14_scale_free_l1.json");
}

/// A14-L1 with `weight_time_numerics = "refined"` (R107, R114), its own result file.
#[test]
fn gate_a14_refined_l1() {
    run_a14(
        "weight_time_numerics = \"refined\"\nweight_time_variation = \"l1\"\n",
        "a14_scale_free_refined_l1.json",
    );
}

fn run_a14(mode: &str, file: &str) {
    let mut rows = Vec::new();
    let mut fails = Vec::new();
    let mut bases: std::collections::HashMap<String, Run> = Default::default();
    type Build = fn(&str, Variant, &str) -> Run;
    let cases: [(&str, &str, Build, &str); 4] = [
        ("kinopt", "", kinopt_front, "loss_type = \"base\""),
        (
            "kinopt",
            "weight_time_vary = \"alpha_beta\"",
            kinopt_front,
            "loss_type = \"base\"",
        ),
        (
            "tfopt",
            "",
            tfopt_front,
            "loss_type = 0\nprediction_transform = \"none\"",
        ),
        (
            "tfopt",
            "weight_time_vary = \"alpha_beta\"",
            tfopt_front,
            "loss_type = 0\nprediction_transform = \"none\"",
        ),
    ];
    for (k, (preset, extra, build, exact)) in cases.into_iter().enumerate() {
        for v in VARIANTS {
            // (iii) on the settings where F scales exactly by 100
            let settings = if v.value_factor != 1.0 {
                format!("{mode}{extra}\n{exact}")
            } else {
                format!("{mode}{extra}")
            };
            let clock = std::time::Instant::now();
            let a = bases
                .entry(format!("{preset} {settings}"))
                .or_insert_with(|| build(&settings, BASE, &format!("{file}-{k}-a")));
            let b = build(&settings, v, &format!("{file}-{k}-b"));
            let mut r = compare(a, &b);
            r["preset"] = preset.into();
            r["settings"] = settings.clone().into();
            r["variant"] = v.name.into();
            r["wall_s_info"] = clock.elapsed().as_secs_f64().into();
            if !r["pass"].as_bool().unwrap() {
                fails.push(format!("{preset} [{settings}] {}", v.name));
            }
            eprintln!(
                "{} {} [{}]: points {}, compared {}, over tol {}, failing A9 {}, max |Δλ̂| {:e}, |Δu| {:e}, |Δv| {:e}, selected {} {}, |Δα,β| {}",
                r["preset"],
                r["variant"],
                settings.replace('\n', " "),
                r["points"],
                r["points_compared_u_v"],
                r["points_over_tol"],
                r["points_failing_a9_reported"],
                r["max_abs_lambda_hat"].as_f64().unwrap(),
                r["max_abs_u"].as_f64().unwrap(),
                r["max_abs_v"].as_f64().unwrap(),
                r["selected_point"]["rule"],
                r["selected_point"]["index"],
                r["selected_point"]["max_abs_alpha_beta"]
            );
            rows.push(r);
        }
    }
    // (iv): one kinase per site and no baseline: no α can vary over t
    let dir = temp(&format!("{file}-kin-none"));
    copy_dir(&fixtures().join("kinopt/smooth_files"), &dir);
    let edges = "source_id,target_id,edge_type,sign,score,evidence_class,source_db,licence\n\
                 P0ZZK1,Q0ZZS1-S-10-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n\
                 P0ZZK1,Q0ZZS2-Y-20-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n\
                 P0ZZK3,Q0ZZS1-T-11-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n\
                 P0ZZK2,P0ZZK1-S-5-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n";
    std::fs::write(dir.join("network/edges.csv"), edges).unwrap();
    let m = std::fs::read_to_string(dir.join("network/manifest.json")).unwrap();
    std::fs::write(
        dir.join("network/manifest.json"),
        m.replace("\"edges\": 9", "\"edges\": 4"),
    )
    .unwrap();
    let text = format!("time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{mode}");
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &dir).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    let f = smooth(fit, &cfg.weight_time, FrontSettings::kinopt(&cfg)).front;
    std::fs::remove_dir_all(&dir).unwrap();
    let ok4 = f.points.len() == 1 && f.warnings.iter().any(|w| w.code == "smooth_static_only");
    if !ok4 {
        fails.push("no time-varying direction".into());
    }
    let row4 = serde_json::json!({
        "preset": "kinopt", "variant": "no time-varying direction (one kinase per site, no baseline)",
        "points": f.points.len(), "directions": f.scales.directions,
        "warnings": f.warnings.iter().map(|w| w.message.clone()).collect::<Vec<_>>(), "pass": ok4,
    });
    eprintln!("{row4}");
    rows.push(row4);
    let out = serde_json::json!({
        "gate": "A14", "numerics": if mode.contains("refined") { "refined" } else { "standard" },
        "variation": if mode.contains("\"l1\"") { "l1" } else { "l2" }, "status": if fails.is_empty() { "pass" } else { "fail" },
        "cpu": std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| s.lines()
            .find(|l| l.starts_with("model name")).map(|l| l[l.find(':').unwrap() + 2..].to_string())),
        "rule": "amendments 7, 8: same number of points; every point's lambda_hat within 1e-6 absolute; u, v within \
                 max(1e-6, tol(run 1) + tol(run 2)) at every point passing A9 in both runs (others reported), tol \
                 the point's first-order tolerance of amendment 8 (rho ||w_c||_1, w_c = H^-1 P_N grad F_c, rho = \
                 max(SPG_PG_TOL, PG_FLOOR); 0 where the curvature is not certified); the selected point's \
                 alpha(t), beta(t) (the run path's selection, weight_time_select) within 1e-6 absolute; a layer \
                 with no time-varying direction gives the static point alone with its Warning",
        "cases": rows, "failures": fails,
    });
    let path = format!("{}/../../gates/results/{file}", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    assert!(fails.is_empty(), "A14 fails: {fails:?}");
}

/// R107, refined mode: where two minima of Φ_λ coexist (the TFOpt fixture's 1-D front has two branches near
/// λ̂ ≈ 10-15), every path point holds the one of lower Φ at its λ: a solve warm-started from either neighbour's Θ
/// finds nothing lower (beyond SELECT_REL). Fails when the bisection warm-starts from one side only (the standard
/// path keeps the upper branch on λ̂ ∈ (10, 15)).
#[test]
fn refined_path_points_hold_the_lower_minimum() {
    let mode = "weight_time_numerics = \"refined\"\n";
    let (fit, cfg) = tfopt_variant(mode, BASE, "lm");
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so =
        SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap();
    let s = FrontSettings::tfopt(&cfg);
    let f = front(&mut so, &best.x, best.kkt.passed, &s, None);
    let pts = &f.points;
    let mut worse = Vec::new();
    for i in 1..pts.len() - 1 {
        let p = &pts[i];
        if p.source != Source::Path {
            continue;
        }
        let lam = (p.lambda_alpha, p.lambda_beta);
        let phi = p.selected().unwrap().value.phi;
        for j in [i - 1, i + 1] {
            let r = solve_phi(
                &so,
                &pts[j].theta,
                lam,
                s.max_iter,
                None,
                &mut so.workspace(),
            );
            if r.phi < phi - SELECT_REL * phi.abs() {
                worse.push((p.lambda_hat_alpha, j, (phi - r.phi) / phi.abs()));
            }
        }
    }
    assert!(
        worse.is_empty(),
        "path points not at the lower minimum (λ̂, from, relative Φ gap): {worse:?}"
    );
}
